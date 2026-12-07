// The outer graph as one StanLIR program, and its runner
// (stanli/stanlir_lower_graph.hpp).
#include <stanli/stanlir_lower_graph.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/optable.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace stanli {

using ForwardFn = void (*)(KernelCtx&);
ForwardFn resolve_forward_fn(const Op& op);  // forward_binding.cpp

namespace ir {

namespace {

// A backward run shorter than this calls its kernels instead of micro-ops.
constexpr size_t kMinMicroRun = 2;

int64_t checked_size(int64_t a, int64_t b) {
  const auto max = static_cast<uint64_t>(std::vector<double>{}.max_size());
  if (a < 0 || b < 0 || static_cast<uint64_t>(a) > max ||
      static_cast<uint64_t>(b) > max - static_cast<uint64_t>(a))
    throw std::length_error("executor arena size overflow");
  return a + b;
}

bool runs_forward(const stanli::Op& op) {
  return op.primal_source < 0 || op.primal_source == op.out;
}

// ---------------------------------------------------------------------------
// Layout: the graph executor's, unchanged.

// A forward-only graph runs its ops once each, in order, so a written slot
// needs storage only from the op that first writes it to the last op that
// reads or writes it. Afterwards its storage goes to a later slot of the
// same length that would have started at the same offset modulo 64 bytes,
// so every kernel sees the alignment it had before. Parameters, pinned slots
// and the slots that cached primals share keep their own storage. Returns
// the new size of the value arena.
int64_t reuse_values(Graph& g, const std::vector<char>& written,
                     const std::vector<int>& primal_sources,
                     const std::vector<uint8_t>& borrowed, int64_t n_params) {
  const size_t n = g.slots.size();
  std::vector<char> fixed(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const Slot& s = g.slots[i];
    fixed[i] = !written[i] || s.is_param || s.pinned || s.len == 0 ||
               (!borrowed.empty() && borrowed[i]) || (int)i == g.result_slot;
  }
  for (size_t i = 0; i < primal_sources.size(); ++i)
    if (primal_sources[i] >= 0) fixed[i] = fixed[(size_t)primal_sources[i]] = 1;
  std::vector<int64_t> last(n, -1);
  std::vector<char> placed(n, 0);
  for (size_t k = 0; k < g.ops.size(); ++k) {
    const stanli::Op& op = g.ops[k];
    if (!runs_forward(op)) continue;
    for (int j = 0; j < op.n_in; ++j) last[(size_t)op.in[j]] = (int64_t)k;
    last[(size_t)op.out] = (int64_t)k;
    if (op.out2 >= 0) last[(size_t)op.out2] = (int64_t)k;
  }
  int64_t top = n_params;
  const auto place_new = [&](Slot& s) {
    const int64_t residue = s.offset % kScratchAlignment;
    top += ((residue - top % kScratchAlignment) + kScratchAlignment) %
           kScratchAlignment;
    s.offset = top;
    top += s.len;
  };
  // Fixed slots keep a region of their own, laid out first.
  for (size_t i = 0; i < n; ++i)
    if (written[i] && !g.slots[i].is_param && fixed[i] &&
        (primal_sources.empty() || primal_sources[i] < 0) &&
        (borrowed.empty() || !borrowed[i])) {
      place_new(g.slots[i]);
      placed[i] = 1;
    }
  std::map<std::pair<int64_t, int64_t>, std::vector<int64_t>> free_blocks;
  const auto place = [&](int slot) {
    if (slot < 0 || placed[(size_t)slot] || fixed[(size_t)slot]) return;
    Slot& s = g.slots[(size_t)slot];
    placed[(size_t)slot] = 1;
    auto found = free_blocks.find({s.len, s.offset % kScratchAlignment});
    if (found != free_blocks.end() && !found->second.empty()) {
      s.offset = found->second.back();
      found->second.pop_back();
      return;
    }
    place_new(s);
  };
  const auto release = [&](int slot, int64_t k) {
    if (slot < 0 || fixed[(size_t)slot] || last[(size_t)slot] != k) return;
    const Slot& s = g.slots[(size_t)slot];
    last[(size_t)slot] = -2;  // released once
    free_blocks[{s.len, s.offset % kScratchAlignment}].push_back(s.offset);
  };
  for (size_t k = 0; k < g.ops.size(); ++k) {
    const stanli::Op& op = g.ops[k];
    if (!runs_forward(op)) continue;
    place(op.out);
    place(op.out2);
    for (int j = 0; j < op.n_in; ++j) release(op.in[j], (int64_t)k);
    release(op.out, (int64_t)k);
    release(op.out2, (int64_t)k);
  }
  // A written slot that no running op touches keeps a region of its own.
  for (size_t i = 0; i < n; ++i)
    if (written[i] && !placed[i] && !fixed[i]) place_new(g.slots[i]);
  return top;
}

// Fills every offset of `p` from p.graph, and the scratch offset of each op.
void lay_out(GraphProgram& p, std::vector<int64_t>& scratch_offsets) {
  Graph& g = p.graph;
  const std::vector<uint8_t>& borrowed = p.borrowed;
  if (g.result_slot < -1 || g.result_slot >= static_cast<int>(g.slots.size()))
    throw std::invalid_argument("result slot is not in the graph");
  // Only parameters and written slots need private value storage. Classify
  // both outputs, including inactive writes: activity is not immutability.
  std::vector<char> written(g.slots.size(), 0);
  bool has_shared_primals = false;
  p.accelerated_ops = false;
  for (const auto& op : g.ops) {
    p.accelerated_ops |= op.opcode >= OP_GEMM_BLAS;
    written[(size_t)op.out] = 1;
    if (op.out2 >= 0) written[(size_t)op.out2] = 1;
    has_shared_primals |= op.primal_source >= 0;
  }
  std::vector<int> primal_sources;
  if (has_shared_primals) {
    primal_sources.assign(g.slots.size(), -1);
    for (const auto& op : g.ops)
      if (op.primal_source >= 0 && op.primal_source != op.out)
        primal_sources[(size_t)op.out] = op.primal_source;
  }
  int64_t off = 0, data_size = 0;
  p.data_offsets.assign(g.slots.size(), -1);
  for (auto& s : g.slots) {
    if (s.is_param) {
      s.offset = off;
      off = checked_size(off, s.len);
    }
  }
  p.n_params = off;
  for (size_t i = 0; i < g.slots.size(); ++i) {
    auto& s = g.slots[i];
    const bool is_borrowed = !borrowed.empty() && borrowed[i];
    if (is_borrowed && (s.is_param || written[i]))
      throw std::invalid_argument("only unwritten data can be borrowed");
    if (s.is_param) continue;
    if (is_borrowed) {
      s.offset = 0;
    } else if (written[i]) {
      if (has_shared_primals && primal_sources[i] >= 0) continue;
      s.offset = off;
      off = checked_size(off, s.len);
    } else {
      s.offset = data_size;
      p.data_offsets[i] = data_size;
      data_size = checked_size(data_size, s.len);
    }
  }
  if (g.forward_only)
    off = reuse_values(g, written, primal_sources, borrowed, p.n_params);
  if (has_shared_primals)
    for (size_t i = 0; i < g.slots.size(); ++i)
      if (primal_sources[i] >= 0)
        g.slots[i].offset = g.slots[(size_t)primal_sources[i]].offset;
  p.n_values = off;
  p.n_data = data_size;
  p.written.assign(written.begin(), written.end());

  // Adjoint addresses never escape the executor, so unlike values they do
  // not need a hole for every externally addressable data slot or for slots
  // whose producer an optimization pass removed. Pack the active cells into
  // one arena. Keeping parameters first preserves the contiguous memcpy of
  // the returned gradient; keeping one arena preserves the single fast
  // memset on dense graphs.
  p.adjoint_offsets.assign(g.slots.size(), -1);
  int64_t adj_off = 0;
  for (size_t i = 0; i < g.slots.size() && !g.forward_only; ++i) {
    const Slot& s = g.slots[i];
    if (s.is_param) {
      p.adjoint_offsets[i] = adj_off;
      adj_off = checked_size(adj_off, s.len);
    }
  }
  for (size_t i = 0; i < g.slots.size() && !g.forward_only; ++i) {
    const Slot& s = g.slots[i];
    if (!s.is_param && (written[i] || (int)i == g.result_slot)) {
      p.adjoint_offsets[i] = adj_off;
      adj_off = checked_size(adj_off, s.len);
    }
  }
  p.n_adjoints = adj_off;
  p.result_adjoint_offset = -1;
  if (g.result_slot >= 0 && !g.forward_only)
    p.result_adjoint_offset = p.adjoint_offsets[(size_t)g.result_slot];

  int64_t scratch = 0, unshared = 0;
  scratch_offsets.clear();
  scratch_offsets.reserve(g.ops.size());
  if (has_shared_primals)
    std::fill(primal_sources.begin(), primal_sources.end(), -1);
  for (const auto& op : g.ops) {
    const Kernel* k = find_kernel(op.opcode);
    if (op.opcode == OP_NONE_ || k == nullptr)
      // Name it. A browser build can be missing a kernel because its
      // density pack has not been loaded yet, and the caller decides what
      // to do from this string.
      throw std::runtime_error(std::string("opcode not registered: ") +
                               opcode_name(op.opcode));
    if (op.primal_source >= 0 && op.primal_source != op.out) {
      const int source = primal_sources[(size_t)op.primal_source];
      if (source < 0)
        throw std::logic_error("cached primal precedes its source");
      scratch_offsets.push_back(scratch_offsets[(size_t)source]);
      continue;
    }
    if (op.primal_source == op.out)
      primal_sources[(size_t)op.out] = (int)scratch_offsets.size();
    const int64_t need =
        k->scratch_size ? k->scratch_size(op, g.slots.data()) : 0;
    // An op's scratch outlives the op only for its own backward, or for a
    // cached primal that reads it there. Without a backward, every op can
    // use the same region. Each op keeps the alignment it would have had in
    // its own region, because a vectorized reduction over scratch rounds
    // differently at a different alignment.
    if (g.forward_only) {
      const int64_t offset = unshared % kScratchAlignment;
      scratch_offsets.push_back(offset);
      scratch = std::max(scratch, checked_size(offset, need));
      unshared = checked_size(unshared, need);
      continue;
    }
    scratch_offsets.push_back(scratch);
    scratch = checked_size(scratch, need);
  }
  p.n_scratch = scratch;
}

// ---------------------------------------------------------------------------
// Native ops.
//
// A scalar graph op becomes a native StanLIR op only when StanLIR's value
// and pullback are the kernel's, bit for bit:
//
// - OP_ADD, OP_SUB, OP_MUL (variant 0): one IEEE operation; the pullbacks
//   add the seed, subtract it, or add seed * other, as add_bwd, sub_bwd and
//   mul_bwd do.
// - OP_NEG: -x, and the pullback subtracts the seed (negu_bwd).
// - The rows of STANLI_SCALAR_UNARY_LIST (UnaryOp::Table): the interpreter
//   and the kernel expand the same VAL and DELTA expressions, and both skip
//   the pullback by the row's topology.
// - OP_COMPARE variants 0..5: CmpOp has the same order, and neither has a
//   pullback.
//
// Every operand must live in the value arena (a parameter or a written
// slot), so each has an adjoint, as the kernel's would; the op must be the
// registered kernel whose fwd_micro and cached_micro describe it, because
// the plan runs those micro-ops. Ops with a second output, dynamic
// lengths, a unit seed, integer or opaque payloads, or a shared primal stay
// CallKernel leaves.
struct NativeForm {
  OpKind kind = OpKind::Const;
  uint16_t sub = 0;
  uint32_t aux = 0;
};

bool resident(const GraphProgram& p, int slot) {
  const Slot& s = p.graph.slots[(size_t)slot];
  return s.len == 1 && (s.is_param || p.written[(size_t)slot]) &&
         (p.borrowed.empty() || !p.borrowed[(size_t)slot]);
}

// Whether the kernel's own micro-ops accept this op's shape. They decide
// from lengths, variant and arity only, never from values.
bool micros_accept(const Kernel& k, const stanli::Op& op) {
  double cell[16] = {};
  KernelCtx ctx;
  ctx.n_in = op.n_in;
  for (int i = 0; i < op.n_in; ++i) {
    ctx.in[i] = Desc{cell + i, 1};
    ctx.in_adj[i] = Desc{cell + 8 + i, 1};
  }
  ctx.out = Desc{cell + 6, 1};
  ctx.out_adj_vec = Desc{cell + 14, 1};
  ctx.variant = op.variant;
  FwdMicro fm{};
  if (!k.fwd_micro || !k.fwd_micro(ctx, fm)) return false;
  if (k.backward == nullptr) return true;
  std::vector<BwdMicro> bm;
  return k.cached_micro && k.cached_micro(ctx, bm);
}

bool native_op_of(const GraphProgram& p, const stanli::Op& op,
                  NativeForm* form) {
  if (op.primal_source >= 0 || op.out2 >= 0 || op.dyn_lengths != 0 ||
      op.unit_seed != 0 || op.n_idata != 0 || op.udata != nullptr ||
      op.idata != nullptr)
    return false;
  if (!resident(p, op.out)) return false;
  for (int i = 0; i < op.n_in; ++i)
    if (!resident(p, op.in[i]) || op.in[i] == op.out) return false;
  NativeForm f;
  switch (op.opcode) {
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
      if (op.n_in != 2 || op.variant != 0) return false;
      f.kind = OpKind::Binary;
      f.sub = (uint16_t)(op.opcode == OP_ADD   ? BinaryOp::Add
                         : op.opcode == OP_SUB ? BinaryOp::Sub
                                               : BinaryOp::Mul);
      break;
    case OP_NEG:
      if (op.n_in != 1 || op.variant != 0) return false;
      f.kind = OpKind::Unary;
      f.sub = (uint16_t)UnaryOp::Neg;
      break;
    case OP_COMPARE:
      if (op.n_in != 2 || op.variant > 5) return false;
      f.kind = OpKind::Cmp;
      f.sub = op.variant;  // Lt, Le, Gt, Ge, Eq, Ne in both
      break;
    case OP_SELECT: {
      // select_forward takes in[1] where the condition is nonzero, else
      // in[2]; select_backward adds the seed to the taken branch's adjoint
      // and nothing to the other, as the two SelectRoute pullbacks do. It
      // has no micro-ops, so the plan runs the kernel on the op's context.
      if (op.n_in != 3) return false;
      const Kernel* k = find_kernel(op.opcode);
      if (k == nullptr || resolve_forward_fn(op) != k->forward) return false;
      f.kind = OpKind::Select;
      *form = f;
      return true;
    }
    default:
      if (!is_table_unary(op.opcode) || op.n_in != 1 || op.variant != 0)
        return false;
      f.kind = OpKind::Unary;
      f.sub = (uint16_t)UnaryOp::Table;
      f.aux = op.opcode;
      break;
  }
  const Kernel* k = find_kernel(op.opcode);
  if (k == nullptr || k->forward != k->fwd_micro_forward ||
      resolve_forward_fn(op) != k->forward)
    return false;
  if (k->backward != nullptr && k->backward != k->cached_micro_backward)
    return false;
  if (f.kind == OpKind::Cmp && k->backward != nullptr) return false;
  if (!micros_accept(*k, op)) return false;
  *form = f;
  return true;
}

// The state a reverse sweep runs with: the caller's resting state with the
// evaluation's reduce context.
EvalState previous_reverse_state(EvalState resting,
                                 ReduceExecutionContext* reduce) {
  resting.reduce = reduce;
  return resting;
}

bool native_from_env(bool requested) {
  if (const char* v = debug_env("STANLI_STANLIR_GRAPH_NATIVE"))
    return v[0] != '0';
  return requested;
}

}  // namespace

// ---------------------------------------------------------------------------
// Lowering

std::shared_ptr<const StanLirProgram> lower_graph(Graph g,
                                                  std::vector<uint8_t> borrowed,
                                                  GraphLowerOptions opt) {
  auto gp = std::make_shared<GraphProgram>();
  GraphProgram& p = *gp;
  p.graph = std::move(g);
  p.graph.compact_idata();
  p.borrowed = std::move(borrowed);
  if (!p.borrowed.empty()) p.borrowed.resize(p.graph.slots.size(), 0);
  p.forward_only = p.graph.forward_only;
  std::vector<int64_t> scratch_offsets;
  lay_out(p, scratch_offsets);
  const bool natives = native_from_env(opt.native_ops);

  const Graph& gr = p.graph;
  const size_t n_slots = gr.slots.size();
  auto m = std::make_shared<Module>();
  for (size_t i = 0; i < n_slots; ++i) {
    const Slot& s = gr.slots[i];
    Type t = s.len == 1 ? Type::scalar() : Type::vec((int32_t)s.len);
    if (s.len != 1) {
      // Lengths past int32 keep the flat count in dims[0..1].
      t.dims[0] = (int32_t)std::min<int64_t>(s.len, INT32_MAX);
    }
    if (s.is_param || p.written[i])
      t.flags = kStaticVar;
    else
      t.flags = kData;
    if (p.adjoint_offsets[i] >= 0) t.flags |= kNeedsAdjoint;
    m->types.push_back(t);
  }
  const auto slot_value = [](int s) { return ValueId{(uint32_t)s}; };
  Builder b(*m);

  // The forward function: every op that runs, in order.
  p.fwd_fn = b.begin_function(p.forward_only ? FunctionRole::WriteArray
                                             : FunctionRole::Fwd);
  for (size_t i = 0; i < n_slots; ++i)
    if (gr.slots[i].is_param)
      m->functions[p.fwd_fn].params.push_back(slot_value((int)i));
  if (gr.result_slot >= 0)
    m->functions[p.fwd_fn].results = {slot_value(gr.result_slot)};

  std::vector<uint32_t> op_site(gr.ops.size(), kNone);
  std::vector<NativeForm> native(gr.ops.size());
  std::vector<uint8_t> is_native(gr.ops.size(), 0);
  const auto add_site = [&](size_t i) {
    const stanli::Op& op = gr.ops[i];
    const Kernel& k = *find_kernel(op.opcode);
    KernelSite s;
    s.opcode = op.opcode;
    s.variant = op.variant;
    s.unit_seed = op.unit_seed != 0;
    s.n_in = (uint8_t)op.n_in;
    s.forward = resolve_forward_fn(op);
    s.backward = k.backward;
    s.primal_reads = k.primal_reads;
    s.scratch_len = k.scratch_size && runs_forward(op)
                        ? k.scratch_size(op, gr.slots.data())
                        : 0;
    s.stateful = k.make_state != nullptr;
    s.make_state = k.make_state;
    for (int j = 0; j < op.n_in; ++j)
      s.in_len[(size_t)j] = gr.slots[(size_t)op.in[j]].len;
    s.out_len = gr.slots[(size_t)op.out].len;
    // idata, udata and the scratch live in the bound context.
    s.prebound = true;
    op_site[i] = b.add_site(std::move(s));
    p.site_op.push_back((uint32_t)i);
    p.site_scratch.push_back(scratch_offsets[i]);
    return op_site[i];
  };
  const auto ins_of = [&](const stanli::Op& op) {
    std::vector<ValueId> ins;
    for (int j = 0; j < op.n_in; ++j) ins.push_back(slot_value(op.in[j]));
    return ins;
  };
  const auto outs_of = [&](const stanli::Op& op) {
    std::vector<ValueId> outs{slot_value(op.out)};
    if (op.out2 >= 0) outs.push_back(slot_value(op.out2));
    return outs;
  };
  const auto mark_native = [&](uint32_t module_op, size_t graph_op) {
    if (p.native_op.size() <= module_op)
      p.native_op.resize(module_op + 1, kNone);
    p.native_op[module_op] = (uint32_t)graph_op;
  };

  for (size_t i = 0; i < gr.ops.size(); ++i) {
    const stanli::Op& op = gr.ops[i];
    if (!runs_forward(op)) continue;
    NativeForm f;
    if (natives && native_op_of(p, op, &f)) {
      is_native[i] = 1;
      native[i] = f;
      ++p.n_native;
      mark_native(
          b.emit(f.kind, f.sub, ins_of(op), {slot_value(op.out)}, f.aux), i);
      continue;
    }
    b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins_of(op),
           outs_of(op), add_site(i), 0, kEffect | kMayThrow);
  }

  // The reverse function: every pullback, in reverse op order.
  if (!p.forward_only) {
    p.bwd_fn = b.begin_function(FunctionRole::Bwd);
    m->functions[p.bwd_fn].params = m->functions[p.fwd_fn].params;
    m->functions[p.bwd_fn].results = m->functions[p.fwd_fn].results;
    for (size_t i = gr.ops.size(); i-- > 0;) {
      const stanli::Op& op = gr.ops[i];
      const Kernel& k = *find_kernel(op.opcode);
      if (k.backward == nullptr) continue;
      if (is_native[i]) {
        const NativeForm& f = native[i];
        const ValueId y = slot_value(op.out);
        const ValueId seed = b.emit1(OpKind::AdjRead, 0, {y}, Type::scalar());
        mark_native((uint32_t)m->ops.size() - 1, i);
        if (f.kind == OpKind::Select) {
          const ValueId c = slot_value(op.in[0]);
          // The kernel visits the taken branch only; route both in its
          // operand order.
          for (int branch = 1; branch <= 2; ++branch)
            mark_native(b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::SelectRoute,
                               {slot_value(op.in[branch]), c, seed}, {},
                               branch == 1 ? 1u : 0u, 0, kEffect),
                        i);
        } else if (f.kind == OpKind::Binary) {
          const ValueId a = slot_value(op.in[0]), c = slot_value(op.in[1]);
          mark_native(
              b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::BinaryRule,
                     {a, c, a, c, y, seed}, {},
                     (uint32_t)f.sub | (1u << 16) | (1u << 17), 0, kEffect),
              i);
        } else {
          const ValueId x = slot_value(op.in[0]);
          mark_native(b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::UnaryRule,
                             {x, x, y, seed}, {},
                             (uint32_t)f.sub | (f.aux << 16), 0, kEffect),
                      i);
        }
        continue;
      }
      const uint32_t site = op_site[i] != kNone ? op_site[i] : add_site(i);
      std::vector<ValueId> ins = ins_of(op), operands = ins;
      operands.insert(operands.end(), ins.begin(), ins.end());
      const std::vector<ValueId> outs = outs_of(op);
      operands.insert(operands.end(), outs.begin(), outs.end());
      operands.insert(operands.end(), outs.begin(), outs.end());
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::BackwardPop, operands,
             {}, site, (uint8_t)op.n_in, kEffect | kMayThrow);
    }
  }
  p.native_op.resize(m->ops.size(), kNone);

  // Values: slots at the executor's offsets, then the adjoint reads.
  p.n_temps = (int64_t)(m->types.size() - n_slots);
  m->storage_of.resize(m->types.size());
  m->val_offset.assign(m->types.size(), 0);
  for (size_t v = 0; v < m->types.size(); ++v) {
    m->storage_of[v] = (uint32_t)v;
    if (v >= n_slots)
      m->val_offset[v] = p.n_values + (int64_t)(v - n_slots);
    else if (gr.slots[v].is_param || p.written[v])
      m->val_offset[v] = gr.slots[v].offset;
  }
  m->n_vals = p.n_values + p.n_temps;
  // One adjoint cell per slot that has adjoint storage, at its offset.
  for (uint32_t fn : {p.fwd_fn, p.bwd_fn}) {
    if (fn == kNone) continue;
    Function& f = m->functions[fn];
    f.val_to_adj_cell.assign(m->types.size(), kNone);
    f.adj_cell_offset.clear();
    for (size_t s = 0; s < n_slots; ++s) {
      if (p.adjoint_offsets[s] < 0) continue;
      f.val_to_adj_cell[s] = (uint32_t)f.adj_cell_offset.size();
      f.adj_cell_offset.push_back(p.adjoint_offsets[s]);
    }
    f.n_adj_cells = (uint32_t)f.adj_cell_offset.size();
    f.n_adj = p.n_adjoints;
  }

  auto prog = std::make_shared<StanLirProgram>();
  prog->kind = ProgramKind::Graph;
  prog->ad.fwd_fn = p.forward_only ? kNone : p.fwd_fn;
  prog->ad.bwd_fn = p.bwd_fn;
  prog->wa_fn = p.forward_only ? p.fwd_fn : kNone;
  prog->has_effect = true;
  prog->ins = {LiveIn{"params", p.n_params, true, true}};
  if (gr.result_slot >= 0)
    prog->outs = {
        LiveOut{"result", gr.slots[(size_t)gr.result_slot].len, false}};
  prog->module = std::move(m);
  prog->graph = std::move(gp);
  return prog;
}

std::unique_ptr<RunnerBackend> make_graph_backend(
    std::shared_ptr<const StanLirProgram> program) {
  return std::make_unique<GraphRunner>(std::move(program));
}

// ---------------------------------------------------------------------------
// GraphRunner

GraphRunner::GraphRunner(std::shared_ptr<const StanLirProgram> program)
    : program_(std::move(program)) {
  if (!program_ || program_->kind != ProgramKind::Graph || !program_->graph ||
      !program_->module)
    throw std::logic_error("StanLIR: a graph runner needs a graph program");
  g_ = program_->graph.get();
  m_ = program_->module.get();
  if (const char* v = debug_env("STANLI_STANLIR_GRAPH_INTERP"))
    interpret_ = v[0] == '1';
}

double* GraphRunner::slot_data(int slot) const {
  const int64_t offset = g_->data_offsets[(size_t)slot];
  if (offset >= 0) return const_cast<double*>(data_) + offset;
  if (!borrowed_.empty() && borrowed_[(size_t)slot])
    return const_cast<double*>(borrowed_[(size_t)slot]);
  return const_cast<double*>(values_.data()) +
         g_->graph.slots[(size_t)slot].offset;
}

KernelCtx GraphRunner::make_ctx(const stanli::Op& op,
                                int64_t scratch_offset) const {
  const Graph& g = g_->graph;
  KernelCtx ctx;
  ctx.n_in = op.n_in;
  for (int i = 0; i < op.n_in; ++i) {
    const Slot& s = g.slots[(size_t)op.in[i]];
    ctx.in[i] = Desc{slot_data(op.in[i]), s.len};
  }
  const Slot& so = g.slots[(size_t)op.out];
  ctx.out = Desc{slot_data(op.out), so.len};
  if (op.out2 >= 0) {
    const Slot& s2 = g.slots[(size_t)op.out2];
    ctx.out2 = Desc{slot_data(op.out2), s2.len};
  }
  ctx.variant = op.variant;
  ctx.unit_seed = op.unit_seed;
  ctx.scratch = scratch_.empty()
                    ? nullptr
                    : const_cast<double*>(scratch_.data()) + scratch_offset;
  ctx.idata = op.idata;
  ctx.udata = op.udata;
  ctx.eval_state = const_cast<EvalState*>(&eval_);
  ctx.n_idata = op.n_idata;
  // A forward-only graph has no adjoints: every input reads as inactive and
  // the output adjoint has no storage.
  if (g.forward_only) {
    for (int i = 0; i < op.n_in; ++i)
      ctx.in_adj[i] = Desc{nullptr, g.slots[(size_t)op.in[i]].len};
    ctx.out_adj_vec = Desc{nullptr, so.len};
    return ctx;
  }
  double* adj = const_cast<double*>(adjoints_.data());
  for (int i = 0; i < op.n_in; ++i) {
    const int si = op.in[i];
    const Slot& s = g.slots[(size_t)si];
    const bool active = s.is_param || g_->written[(size_t)si];
    ctx.in_adj[i] =
        Desc{active ? adj + g_->adjoint_offsets[(size_t)si] : nullptr, s.len};
  }
  const int64_t out_adj_off = g_->adjoint_offsets[(size_t)op.out];
  if (so.len == 1) ctx.out_adj = adjoints_[(size_t)out_adj_off];
  ctx.out_adj_vec = Desc{adj + out_adj_off, so.len};
  if (op.out2 >= 0)
    ctx.out2_adj = adjoints_[(size_t)g_->adjoint_offsets[(size_t)op.out2]];
  return ctx;
}

void GraphRunner::bind(const double* data,
                       const std::vector<const double*>& borrowed) {
  const Graph& g = g_->graph;
  values_.assign((size_t)(g_->n_values + g_->n_temps), 0.0);
  adjoints_.assign((size_t)g_->n_adjoints, 0.0);
  scratch_.assign((size_t)g_->n_scratch, 0.0);
  data_ = data;
  borrowed_ = borrowed;
  if (!borrowed_.empty()) borrowed_.resize(g.slots.size(), nullptr);

  const size_t n_sites = m_->sites.size();
  // Contexts never move after this: plans and micro-ops point into them.
  std::vector<uint32_t> native_graph_ops;
  native_ctx_of_.assign(m_->ops.size(), kNone);
  {
    std::map<uint32_t, uint32_t> ctx_of_graph_op;
    for (size_t j = 0; j < g_->native_op.size(); ++j) {
      const uint32_t gi = g_->native_op[j];
      if (gi == kNone) continue;
      auto it = ctx_of_graph_op.find(gi);
      if (it == ctx_of_graph_op.end()) {
        it = ctx_of_graph_op
                 .emplace(gi, (uint32_t)(n_sites + native_graph_ops.size()))
                 .first;
        native_graph_ops.push_back(gi);
      }
      native_ctx_of_[j] = it->second;
    }
  }
  ctxs_.clear();
  ctxs_.reserve(n_sites + native_graph_ops.size());
  states_.clear();
  state_ptrs_.assign(n_sites, nullptr);
  site_fns_.clear();
  for (size_t k = 0; k < n_sites; ++k) {
    const stanli::Op& op = g.ops[g_->site_op[k]];
    ctxs_.push_back(make_ctx(op, g_->site_scratch[k]));
    const KernelSite& site = m_->sites[k];
    site_fns_.push_back(reinterpret_cast<const void*>(site.forward));
    site_fns_.push_back(reinterpret_cast<const void*>(site.backward));
    if (site.make_state) {
      std::unique_ptr<KernelState> state(site.make_state(op, g.slots.data()));
      if (state) {
        ctxs_.back().state = state.get();
        state_ptrs_[k] = state.get();
        states_.push_back(std::move(state));
      }
    }
  }
  for (uint32_t gi : native_graph_ops) ctxs_.push_back(make_ctx(g.ops[gi], 0));

  frame_.vals = values_.data();
  frame_.n_vals = (int64_t)values_.size();
  frame_.adj = adjoints_.data();
  frame_.n_adj = (int64_t)adjoints_.size();
  frame_.data = data_;
  frame_.pool = m_->pool.data();
  frame_.ctxs = ctxs_.data();
  frame_.n_ctxs = (int64_t)n_sites;
  frame_.fns = stanli_jit_default_fns();
  frame_.site_fns = site_fns_.data();
  frame_.eval_state = &eval_;
  frame_.states = state_ptrs_.data();
  frame_.module = m_;
  compile_plans();
}

void GraphRunner::compile_plans() {
  const Graph& g = g_->graph;
  fwd_.clear();
  fwd_micro_.clear();
  fwd_runs_.clear();
  fwd_opcode_.clear();
  const Region& fr = m_->regions[m_->functions[g_->fwd_fn].body];
  for (uint32_t oi : fr.ops) {
    const Op& op = m_->ops[oi];
    if (op.kind == OpKind::CallKernel) {
      fwd_.push_back(FwdStep{m_->sites[op.aux].forward, &ctxs_[op.aux]});
      fwd_opcode_.push_back(m_->sites[op.aux].opcode);
      continue;
    }
    const uint32_t gi = g_->native_op[oi];
    if (gi == kNone)
      throw std::logic_error("StanLIR: the graph plan cannot run an op");
    const stanli::Op& gop = g.ops[gi];
    const Kernel& nk = *find_kernel(gop.opcode);
    KernelCtx* nctx = &ctxs_[native_ctx_of_[oi]];
    FwdMicro micro{};
    if (!nk.fwd_micro || !nk.fwd_micro(*nctx, micro)) {
      // No micro form: the kernel itself is the op's exact definition.
      fwd_.push_back(FwdStep{resolve_forward_fn(gop), nctx});
      fwd_opcode_.push_back(gop.opcode);
      continue;
    }
    micro.opcode = gop.opcode;
    if (fwd_.empty() || fwd_.back().fn != nullptr) {
      fwd_.push_back(FwdStep{nullptr, nullptr});
      fwd_opcode_.push_back(gop.opcode);
      fwd_runs_.push_back(MicroRun{(uint32_t)fwd_micro_.size(),
                                   (uint32_t)fwd_micro_.size(),
                                   (uint32_t)(fwd_.size() - 1)});
    }
    fwd_micro_.push_back(micro);
    fwd_runs_.back().end = (uint32_t)fwd_micro_.size();
  }
  // Each run becomes an ordinary step: a context whose udata names the
  // run, so the forward loop stays one indirect call per step.
  run_ranges_.resize(fwd_runs_.size());
  run_ctxs_.assign(fwd_runs_.size(), KernelCtx{});
  for (size_t r = 0; r < fwd_runs_.size(); ++r) {
    const MicroRun& run = fwd_runs_[r];
    run_ranges_[r] = FwdMicroRange{fwd_micro_.data() + run.begin,
                                   fwd_micro_.data() + run.end};
    run_ctxs_[r].udata = &run_ranges_[r];
    fwd_[run.at] = FwdStep{&run_fwd_micro_step, &run_ctxs_[r]};
  }

  bwd_.clear();
  micro_.clear();
  micro_runs_.clear();
  fused_.clear();
  bwd_opcode_.clear();
  if (g_->bwd_fn == kNone) return;
  struct Pending {
    KernelCtx* ctx;
    KernelFn backward;
    CachedMicroFn micro;
    uint16_t opcode;
    bool native;
  };
  std::vector<Pending> pending;
  size_t run_start = 0;
  const auto close_run = [&] {
    if (pending.empty()) return;
    bool any_native = false;
    for (const Pending& q : pending) any_native |= q.native;
    if (micro_.size() - run_start >= kMinMicroRun || any_native) {
      micro_runs_.push_back(MicroRun{
          (uint32_t)run_start, (uint32_t)micro_.size(), (uint32_t)bwd_.size()});
      bwd_.push_back(BwdStep{nullptr, nullptr, nullptr});
      bwd_opcode_.push_back(pending.front().opcode);
      for (const Pending& q : pending)
        fused_.push_back(FusedOp{q.ctx, q.micro, q.opcode});
    } else {
      micro_.resize(run_start);
      for (const Pending& q : pending) {
        bwd_.push_back(BwdStep{q.backward, q.ctx, nullptr});
        bwd_opcode_.push_back(q.opcode);
      }
    }
    pending.clear();
  };
  const auto try_micro = [&](KernelCtx* ctx, const Kernel& k, uint16_t opcode,
                             KernelFn backward, bool native) {
    const size_t before = micro_.size();
    if (pending.empty()) run_start = before;
    if (!k.cached_micro(*ctx, micro_)) {
      micro_.resize(before);
      return false;
    }
    for (size_t i = before; i < micro_.size(); ++i) micro_[i].opcode = opcode;
    if (micro_.size() != before || native)
      pending.push_back(Pending{ctx, backward, k.cached_micro, opcode, native});
    return true;
  };
  const Region& br = m_->regions[m_->functions[g_->bwd_fn].body];
  uint32_t last_native = kNone;
  for (uint32_t oi : br.ops) {
    const Op& op = m_->ops[oi];
    if (op.kind == OpKind::AdjRead) continue;
    if (op.kind == OpKind::AdjAccum) {
      const uint32_t gi = g_->native_op[oi];
      if (gi == kNone)
        throw std::logic_error("StanLIR: the graph plan cannot run an op");
      // One graph op's pullback can be several AdjAccum ops (Select's two
      // routes); its kernel or micro-ops cover all of them.
      if (gi == last_native) continue;
      last_native = gi;
      const stanli::Op& gop = g.ops[gi];
      const Kernel& k = *find_kernel(gop.opcode);
      KernelCtx* nctx = &ctxs_[native_ctx_of_[oi]];
      if (k.cached_micro && try_micro(nctx, k, gop.opcode, k.backward, true))
        continue;
      close_run();
      bwd_.push_back(BwdStep{k.backward, nctx, nullptr});
      bwd_opcode_.push_back(gop.opcode);
      continue;
    }
    last_native = kNone;
    if (op.kind != OpKind::CallKernel)
      throw std::logic_error("StanLIR: the graph plan cannot run an op");
    const KernelSite& site = m_->sites[op.aux];
    const stanli::Op& gop = g.ops[g_->site_op[op.aux]];
    const Kernel& k = *find_kernel(gop.opcode);
    KernelCtx* ctx = &ctxs_[op.aux];
    if (gop.out2 < 0 && k.cached_micro &&
        (gop.opcode != OP_INDEX || !g.has_mutable_idata()) &&
        try_micro(ctx, k, gop.opcode, site.backward, false))
      continue;
    close_run();
    const double* out2 =
        gop.out2 >= 0 ? adjoints_.data() + g_->adjoint_offsets[(size_t)gop.out2]
                      : nullptr;
    bwd_.push_back(BwdStep{site.backward, ctx, out2});
    bwd_opcode_.push_back(gop.opcode);
  }
  close_run();
}

void GraphRunner::refresh_micros() {
  micro_.clear();
  for (const FusedOp& f : fused_) {
    const size_t before = micro_.size();
    f.fn(*f.ctx, micro_);
    for (size_t i = before; i < micro_.size(); ++i) micro_[i].opcode = f.opcode;
  }
}

void GraphRunner::rebind_data(const double* data) {
  data_ = data;
  frame_.data = data;
  const Graph& g = g_->graph;
  for (size_t k = 0; k < g_->site_op.size(); ++k) {
    const stanli::Op& op = g.ops[g_->site_op[k]];
    for (int i = 0; i < op.n_in; ++i) {
      const int64_t offset = g_->data_offsets[(size_t)op.in[i]];
      if (offset >= 0) ctxs_[k].in[i].data = const_cast<double*>(data) + offset;
    }
  }
  // Native operands live in the value arena; only fused kernels can read
  // shared data.
  refresh_micros();
}

void GraphRunner::rebind_input(int slot, const double* data) {
  const Graph& g = g_->graph;
  for (size_t k = 0; k < g_->site_op.size(); ++k) {
    const stanli::Op& op = g.ops[g_->site_op[k]];
    for (int i = 0; i < op.n_in; ++i)
      if (op.in[i] == slot) ctxs_[k].in[i].data = const_cast<double*>(data);
  }
  if (!fused_.empty()) refresh_micros();
}

void GraphRunner::copy_state_from(const GraphRunner& src) {
  std::copy(src.values_.begin(), src.values_.end(), values_.begin());
  for (size_t k = 0; k < state_ptrs_.size(); ++k)
    if (state_ptrs_[k] && src.state_ptrs_[k])
      state_ptrs_[k]->clone_from(*src.state_ptrs_[k]);
}

int32_t GraphRunner::interpret_fn(uint32_t fn) {
  frame_.exception = nullptr;
  if (interpret(*m_, fn, frame_) == 0) return 0;
  std::exception_ptr e = frame_.exception;
  frame_.exception = nullptr;
  if (!e) throw std::logic_error("StanLIR: failure without an exception");
  std::rethrow_exception(e);
}

void GraphRunner::run_fwd_micro_step(KernelCtx& ctx) {
  const auto* range = static_cast<const FwdMicroRange*>(ctx.udata);
  run_fwd_micros(range->begin, range->end);
}

void GraphRunner::run_forward_plan() {
  // Unrolled by hand: four separate indirect-call sites predict
  // independently, and the loop bookkeeping amortizes.
  const size_t n = fwd_.size();
  const FwdStep* s = fwd_.data();
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    s[i].fn(*s[i].ctx);
    s[i + 1].fn(*s[i + 1].ctx);
    s[i + 2].fn(*s[i + 2].ctx);
    s[i + 3].fn(*s[i + 3].ctx);
  }
  for (; i < n; ++i) s[i].fn(*s[i].ctx);
}

void GraphRunner::run_forward_profiled() {
  size_t r = 0;
  for (size_t i = 0; i < fwd_.size(); ++i) {
    const FwdStep& s = fwd_[i];
    if (s.fn != &run_fwd_micro_step) {
      const auto t0 = std::chrono::steady_clock::now();
      s.fn(*s.ctx);
      const auto t1 = std::chrono::steady_clock::now();
      ProfEntry& e = prof_[fwd_opcode_[i]];
      ++e.calls;
      e.fwd_ns +=
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
      e.elems += s.ctx->out.len;
      continue;
    }
    const MicroRun run = fwd_runs_[r++];
    for (uint32_t k = run.begin; k < run.end; ++k) {
      const auto t0 = std::chrono::steady_clock::now();
      run_fwd_micros(&fwd_micro_[k], &fwd_micro_[k] + 1);
      const auto t1 = std::chrono::steady_clock::now();
      ProfEntry& e = prof_[fwd_micro_[k].opcode];
      ++e.calls;
      e.fwd_ns +=
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
      e.elems += 1;
    }
  }
}

void GraphRunner::run_forward(const EvalState& state) {
  struct RestoreState {
    EvalState& slot;
    EvalState previous;
    ~RestoreState() { slot = previous; }
  } restore{eval_, eval_};
  eval_ = state;
  if (interpret_) {
    interpret_fn(g_->fwd_fn);
    return;
  }
  if (profile_) {
    run_forward_profiled();
    return;
  }
  run_forward_plan();
}

namespace {

template <class Step>
inline void run_bwd_step(const Step& s) {
  KernelCtx& ctx = *s.ctx;
  // The only fields that move between evaluations: the scalar adjoints,
  // which kernels take by value.
  if (ctx.out_adj_vec.len == 1) ctx.out_adj = ctx.out_adj_vec.data[0];
  if (s.out2_adj) ctx.out2_adj = *s.out2_adj;
  s.fn(ctx);
}

inline void run_micro_range(const BwdMicro* m, const BwdMicro* end) {
  for (; m != end; ++m) run_bwd_micro(*m);
}

template <class Steps, class Runs>
[[gnu::noinline]] void reverse_dense_micro(const Steps& bwd, const Runs& runs,
                                           const std::vector<BwdMicro>& micro) {
  size_t run = 0;
  for (const auto& s : bwd) {
    if (s.fn) {
      run_bwd_step(s);
      continue;
    }
    const auto r = runs[run++];
    run_micro_range(micro.data() + r.begin, micro.data() + r.end);
  }
}

template <class Steps, class Runs>
[[gnu::noinline]] void reverse_sparse_micro(
    const Steps& bwd, const Runs& runs, const std::vector<BwdMicro>& micro) {
  const auto plain = [&](size_t i, const size_t end) {
    for (; i + 4 <= end; i += 4) {
      run_bwd_step(bwd[i]);
      run_bwd_step(bwd[i + 1]);
      run_bwd_step(bwd[i + 2]);
      run_bwd_step(bwd[i + 3]);
    }
    for (; i < end; ++i) run_bwd_step(bwd[i]);
  };
  size_t pos = 0;
  for (const auto& r : runs) {
    plain(pos, r.at);
    run_micro_range(micro.data() + r.begin, micro.data() + r.end);
    pos = r.at + 1;
  }
  plain(pos, bwd.size());
}

}  // namespace

void GraphRunner::run_reverse_plan() {
  const size_t nb = bwd_.size();
  if (!micro_runs_.empty()) {
    if (micro_.size() * 2 < nb)
      reverse_sparse_micro(bwd_, micro_runs_, micro_);
    else
      reverse_dense_micro(bwd_, micro_runs_, micro_);
    return;
  }
  size_t i = 0;
  for (; i + 4 <= nb; i += 4) {
    run_bwd_step(bwd_[i]);
    run_bwd_step(bwd_[i + 1]);
    run_bwd_step(bwd_[i + 2]);
    run_bwd_step(bwd_[i + 3]);
  }
  for (; i < nb; ++i) run_bwd_step(bwd_[i]);
}

void GraphRunner::run_reverse_profiled() {
  size_t run = 0;
  for (size_t i = 0; i < bwd_.size(); ++i) {
    const BwdStep& step = bwd_[i];
    if (!step.fn) {
      const MicroRun r = micro_runs_[run++];
      for (uint32_t k = r.begin; k < r.end; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        run_bwd_micro(micro_[k]);
        prof_[micro_[k].opcode].bwd_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0)
                .count();
      }
      continue;
    }
    KernelCtx& ctx = *step.ctx;
    if (ctx.out_adj_vec.len == 1) ctx.out_adj = ctx.out_adj_vec.data[0];
    if (step.out2_adj) ctx.out2_adj = *step.out2_adj;
    const auto t0 = std::chrono::steady_clock::now();
    step.fn(ctx);
    prof_[bwd_opcode_[i]].bwd_ns +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
  }
}

void GraphRunner::reverse_sweep() {
  if (interpret_)
    interpret_fn(g_->bwd_fn);
  else if (profile_)
    run_reverse_profiled();
  else
    run_reverse_plan();
}

void GraphRunner::run_reverse(double seed, double* grad,
                              ReduceExecutionContext* reduce) {
  if (g_->bwd_fn == kNone)
    throw std::logic_error("a forward-only graph has no gradient");
  struct RestoreState {
    EvalState& state;
    EvalState previous;
    ~RestoreState() { state = previous; }
  } restore{eval_, eval_};
  eval_.reduce = reduce;
  if (!adjoints_.empty())
    std::memset(adjoints_.data(), 0, sizeof(double) * adjoints_.size());
  adjoints_[(size_t)g_->result_adjoint_offset] = seed;
  reverse_sweep();
  if (g_->n_params)
    std::memcpy(grad, adjoints_.data(), sizeof(double) * g_->n_params);
}

double GraphRunner::run_gradient(const EvalState& state, double* grad) {
  if (g_->bwd_fn == kNone)
    throw std::logic_error("a forward-only graph has no gradient");
  struct RestoreState {
    EvalState& slot;
    EvalState previous;
    ~RestoreState() { slot = previous; }
  } restore{eval_, eval_};
  eval_ = state;
  if (interpret_)
    interpret_fn(g_->fwd_fn);
  else if (profile_)
    run_forward_profiled();
  else
    run_forward_plan();
  const double v = result();
  // The reverse sweep sees only the reduce context of the evaluation, as
  // Executor::reverse sets it.
  eval_ = previous_reverse_state(restore.previous, state.reduce);
  if (!adjoints_.empty())
    std::memset(adjoints_.data(), 0, sizeof(double) * adjoints_.size());
  adjoints_[(size_t)g_->result_adjoint_offset] = 1.0;
  reverse_sweep();
  if (g_->n_params)
    std::memcpy(grad, adjoints_.data(), sizeof(double) * g_->n_params);
  return v;
}

void GraphRunner::set_profile(bool on) {
  profile_ = on;
  if (on && prof_.empty()) prof_.resize(OP_COUNT_);
}

std::string GraphRunner::profile_report() const {
  int64_t grand = 0;
  for (const auto& e : prof_) grand += e.fwd_ns + e.bwd_ns;
  if (grand == 0) return "";
  // Opcodes by total time, descending.
  std::vector<uint16_t> order;
  for (uint16_t op = 0; op < prof_.size(); ++op)
    if (prof_[op].calls > 0 || prof_[op].bwd_ns > 0) order.push_back(op);
  std::sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
    return prof_[a].fwd_ns + prof_[a].bwd_ns >
           prof_[b].fwd_ns + prof_[b].bwd_ns;
  });
  char line[160];
  std::string out;
  std::snprintf(line, sizeof line, "%-22s %10s %12s %12s %6s %12s\n", "opcode",
                "calls", "fwd ns", "bwd ns", "%", "elems");
  out += line;
  for (uint16_t op : order) {
    const ProfEntry& e = prof_[op];
    std::snprintf(line, sizeof line,
                  "%-22s %10lld %12lld %12lld %5.1f%% %12lld\n",
                  opcode_name(op), (long long)e.calls, (long long)e.fwd_ns,
                  (long long)e.bwd_ns,
                  100.0 * (double)(e.fwd_ns + e.bwd_ns) / (double)grand,
                  (long long)e.elems);
    out += line;
  }
  std::snprintf(line, sizeof line, "%-22s %10s %12lld ns total\n", "", "",
                (long long)grand);
  out += line;
  return out;
}

int64_t GraphRunner::storage_bytes() const {
  const auto bytes = [](const auto& v) {
    return static_cast<int64_t>(v.size() * sizeof(v[0]));
  };
  return bytes(values_) + bytes(adjoints_) + bytes(scratch_) + bytes(ctxs_) +
         bytes(fwd_) + bytes(bwd_) + bytes(fwd_micro_) + bytes(micro_) +
         bytes(run_ctxs_);
}

void GraphRunner::load_params(const double* in) {
  if (in && in != values_.data() && g_->n_params)
    std::memcpy(values_.data(), in, sizeof(double) * g_->n_params);
}

double GraphRunner::result() const {
  const int r = g_->graph.result_slot;
  return r >= 0 ? slot_data(r)[0] : 0.0;
}

double GraphRunner::forward(const double* in, double* out) {
  load_params(in);
  run_forward(EvalState{});
  const double v = result();
  if (out) *out = v;
  return v;
}

void GraphRunner::reverse(const double*, double lp_adj, double* in_adj) {
  run_reverse(lp_adj, in_adj, nullptr);
}

double GraphRunner::forward_values(const double* in, double* out) {
  load_params(in);
  EvalState state;
  state.values_only = true;
  state.no_reverse = g_->forward_only;
  run_forward(state);
  const double v = result();
  if (out) *out = v;
  return v;
}

void GraphRunner::write_array(const double* in, double* out, WaRng* rng) {
  load_params(in);
  EvalState state;
  state.wa_rng = rng;
  state.no_reverse = true;
  run_forward(state);
  const int r = g_->graph.result_slot;
  if (out && r >= 0)
    std::memcpy(out, slot_data(r),
                sizeof(double) * (size_t)g_->graph.slots[(size_t)r].len);
}

}  // namespace ir
}  // namespace stanli
