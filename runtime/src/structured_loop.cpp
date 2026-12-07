#include <stanli/builtin_registry.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/stanlir_lower_loop.hpp>
#include <stanli/structured_loop.hpp>
#include <stanli/optable.hpp>
#include <stan/math/prim/fun/linspaced_int_array.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli {
namespace {

constexpr int64_t exact_limit = int64_t{1} << 52;
int64_t add(int64_t a, int64_t b) {
  if (a < 0 || b < 0 || a > exact_limit - b)
    throw std::length_error("structured loop storage overflow");
  return a + b;
}
int64_t mul(int64_t a, int64_t b) {
  if (a < 0 || b < 0 || (b != 0 && a > exact_limit / b))
    throw std::length_error("structured loop storage overflow");
  return a * b;
}
using Node = StructuredLoop::Node;

struct IndexInputLayout {
  int expected = 0;
  int selector_end = 0;
  int rhs = -1;
};
bool index_input_layout(const DynamicIndexSpec& p, bool update,
                        IndexInputLayout& result) noexcept {
  if (p.input_count < 0 || p.input_count > 6) return false;
  if (!update) {
    if (p.rhs_input != -1) return false;
    if (p.input_count == 0) {
      result = {2, 2, -1};
      return true;
    }
    if (p.input_count < 2) return false;
    result = {p.input_count, p.input_count, -1};
    return true;
  }
  if (p.input_count == 0) {
    if (p.rhs_input != -1) return false;
    result = {3, 2, 2};
    return true;
  }
  if (p.input_count < 3 || p.rhs_input != p.input_count - 1) return false;
  result = {p.input_count, p.rhs_input, p.rhs_input};
  return true;
}
IndexInputLayout require_index_input_layout(const DynamicIndexSpec& p,
                                            bool update) {
  IndexInputLayout result;
  if (!index_input_layout(p, update, result))
    throw std::logic_error("invalid structured index input count");
  return result;
}
bool index_selection_is_ordered_unique(const DynamicIndexSpec& p) {
  return std::all_of(p.axes.begin(), p.axes.end(), [](const auto& axis) {
    return axis.kind != DynamicIndexSpec::Axis::Multi || axis.count <= 1;
  });
}

void slot(const StructuredLoop& p, int s) {
  if (s < 0 || static_cast<size_t>(s) >= p.body.slots.size())
    throw std::invalid_argument("structured loop invalid slot");
}
void scalar(const StructuredLoop& p, int s) {
  slot(p, s);
  if (p.body.slots[s].len != 1)
    throw std::invalid_argument("structured loop control needs a scalar");
}
int64_t length(const StructuredLoop& p, int s) {
  return s < 0 ? 0 : p.body.slots[static_cast<size_t>(s)].len;
}

int update_rhs(const Op& op) {
  const auto* spec = static_cast<const DynamicIndexSpec*>(op.udata);
  IndexInputLayout layout;
  if (op.opcode != OP_SET_INDEX_DYNAMIC || !spec ||
      !index_input_layout(*spec, true, layout) || op.n_in != layout.expected)
    return -1;
  return op.in[layout.rhs];
}

void prepare_node(StructuredLoop& p, Node& n, unsigned depth,
                  unsigned loop_depth, std::vector<char>& out_seen) {
  if (depth > 256) throw std::length_error("structured loop nesting limit");
  ++p.node_count;
  if (n.storage != Node::InPlace) n.storage = Node::Retained;
  n.active = false;
  n.reuse_primal_output = false;
  n.primal_contract_variant = 0;
  n.primal_contract = nullptr;
  n.invariant_loop = -1;
  n.site = ~uint32_t{0};
  n.workspace = -1;
  n.loop_index = -1;
  const bool loop = n.kind == Node::For || n.kind == Node::While;
  if (loop) {
    if (p.loop_count >= static_cast<size_t>(std::numeric_limits<int>::max()))
      throw std::length_error("too many structured loops");
    n.loop_index = static_cast<int>(p.loop_count++);
  }
  switch (n.kind) {
    case Node::Sequence:
      break;
    case Node::KernelCall: {
      if (p.site_count >= std::numeric_limits<uint32_t>::max())
        throw std::length_error("too many structured kernel call sites");
      n.site = static_cast<uint32_t>(p.site_count++);
      if (n.op < 0 || static_cast<size_t>(n.op) >= p.body.ops.size())
        throw std::invalid_argument("structured loop invalid operation");
      const Op& op = p.body.ops[n.op];
      if (op.n_in < 0 || op.n_in > 6)
        throw std::invalid_argument("structured loop invalid arity");
      slot(p, op.out);
      if (op.out2 >= 0) scalar(p, op.out2);
      for (int k = 0; k < op.n_in; ++k) slot(p, op.in[k]);
      if (op.opcode == OP_SET_INDEX_INPLACE ||
          op.opcode == OP_SET_SLICE_INPLACE ||
          op.opcode == OP_SET_SLICE_STRIDED_INPLACE || op.opcode == OP_ISLAND ||
          op.opcode == OP_LOOP || op.opcode == OP_REGION_MAP)
        throw std::invalid_argument("unsupported structured body operation");
      if (out_seen[op.out] || (op.out2 >= 0 && out_seen[op.out2]) ||
          op.out2 == op.out)
        throw std::invalid_argument("structured kernel outputs must be unique");
      out_seen[op.out] = 1;
      if (op.out2 >= 0) out_seen[op.out2] = 1;
      const Kernel* k = find_kernel(op.opcode);
      if (!k)
        throw std::invalid_argument("unregistered structured body kernel");
      if (k->make_state)
        throw std::invalid_argument(
            "stateful structured body kernel is unsupported");
      if (!n.forward) n.forward = k->forward;
      if (!n.backward) n.backward = k->backward;
      n.kernel_scratch =
          k->scratch_size ? k->scratch_size(op, p.body.slots.data()) : 0;
      if (n.kernel_scratch < 0)
        throw std::invalid_argument("negative structured kernel scratch");
      if (n.storage == Node::InPlace &&
          (update_rhs(op) < 0 || length(p, op.out) != length(p, op.in[0])))
        throw std::invalid_argument("invalid in-place structured update");
      break;
    }
    case Node::Alias:
      slot(p, n.dst);
      slot(p, n.src);
      if (p.body.slots[n.dst].len != p.body.slots[n.src].len)
        throw std::invalid_argument("structured assignment changes shape");
      break;
    case Node::If:
      scalar(p, n.condition);
      if (n.children.size() != 2)
        throw std::invalid_argument("structured branch needs two arms");
      break;
    case Node::For:
      scalar(p, n.lower);
      scalar(p, n.upper);
      scalar(p, n.iterator);
      if (n.children.size() != 1)
        throw std::invalid_argument("invalid structured for");
      break;
    case Node::While:
      scalar(p, n.condition);
      if (n.children.size() != 2)
        throw std::invalid_argument("invalid structured while");
      break;
    case Node::Break:
    case Node::Continue:
      if (!loop_depth) throw std::invalid_argument("unbound structured exit");
      break;
    case Node::Target:
      scalar(p, n.src);
      if (!p.has_target)
        throw std::invalid_argument("structured target needs a target output");
      break;
  }
  for (auto& c : n.children)
    prepare_node(p, c, depth + 1, loop_depth + loop, out_seen);
}

template <class F>
void walk(Node& n, std::vector<int>& loops, F& f) {
  f(n, loops);
  const bool loop = n.kind == Node::For || n.kind == Node::While;
  if (loop) loops.push_back(n.loop_index);
  for (auto& c : n.children) walk(c, loops, f);
  if (loop) loops.pop_back();
}

struct SlotUses {
  std::vector<int> kernel, alias, target, control;
  std::vector<char> output;
  explicit SlotUses(const StructuredLoop& p)
      : kernel(p.body.slots.size(), 0),
        alias(p.body.slots.size(), 0),
        target(p.body.slots.size(), 0),
        control(p.body.slots.size(), 0),
        output(p.body.slots.size(), 0) {
    for (int s : p.outputs) output[s] = 1;
  }
};

void fuse_updates(StructuredLoop& p, Node& n, SlotUses& uses) {
  if (n.kind == Node::Sequence) {
    for (size_t i = 0; i + 1 < n.children.size(); ++i) {
      Node& k = n.children[i];
      const Node& next = n.children[i + 1];
      if (k.kind != Node::KernelCall || k.storage == Node::InPlace) continue;
      const Op& op = p.body.ops[k.op];
      const int rhs = update_rhs(op);
      const int o = op.out, base = op.in[0];
      if (rhs < 0 || op.out2 >= 0 || next.kind != Node::Alias ||
          next.dst != base || next.src != o || length(p, o) != length(p, base))
        continue;
      bool base_reused = false;
      for (int j = 1; j < op.n_in; ++j) base_reused |= op.in[j] == base;
      if (base_reused || uses.kernel[o] != 0 || uses.alias[o] != 1 ||
          uses.target[o] != 0 || uses.control[o] != 0 || uses.output[o])
        continue;
      k.storage = Node::InPlace;
      --uses.alias[o];
      n.children.erase(n.children.begin() + static_cast<ptrdiff_t>(i + 1));
    }
  }
  for (auto& c : n.children) fuse_updates(p, c, uses);
}

void index_forward(KernelCtx& c);

// Whether a call can record as a gather in a frozen stream (gather_eligible
// adds a runtime check that the selectors are constant). Reusing a cached
// active primal records a generic adjoint call instead, and still pays for
// a new adjoint and a tape record on every trip. For a gather the cache
// saves only the copy of the selected cells, so it costs more than it saves.
bool replays_as_gather(const Node& n, const Op& op) {
  return n.forward == index_forward && op.out2 < 0 && !op.dyn_lengths &&
         op.udata;
}

void classify(StructuredLoop& p) {
  const size_t slots = p.body.slots.size();
  SlotUses uses(p);
  std::vector<int> loops;
  auto count_uses = [&](Node& n, const std::vector<int>&) {
    switch (n.kind) {
      case Node::KernelCall: {
        const Op& op = p.body.ops[n.op];
        for (int k = 0; k < op.n_in; ++k) ++uses.kernel[op.in[k]];
        break;
      }
      case Node::Alias:
        ++uses.alias[n.src];
        break;
      case Node::Target:
        ++uses.target[n.src];
        break;
      case Node::If:
      case Node::While:
        ++uses.control[n.condition];
        break;
      case Node::For:
        ++uses.control[n.lower];
        ++uses.control[n.upper];
        break;
      default:
        break;
    }
  };
  walk(p.root, loops, count_uses);
  fuse_updates(p, p.root, uses);

  std::vector<char> active(slots, 0);
  for (const auto& in : p.imports)
    if (in.active) active[in.slot] = 1;
  bool changed = true;
  auto propagate = [&](Node& n, const std::vector<int>&) {
    if (n.kind == Node::Alias) {
      if (active[n.src] && !active[n.dst]) active[n.dst] = changed = true;
      return;
    }
    if (n.kind != Node::KernelCall || !n.backward) return;
    const Op& op = p.body.ops[n.op];
    if (n.storage == Node::InPlace) {
      const int base = op.in[0];
      if (active[update_rhs(op)] && !active[base])
        active[base] = changed = true;
      return;
    }
    bool any = false;
    for (int k = 0; k < op.n_in; ++k) any |= active[op.in[k]] != 0;
    if (!any) return;
    if (!active[op.out]) active[op.out] = changed = true;
    if (op.out2 >= 0 && !active[op.out2]) active[op.out2] = changed = true;
  };
  while (changed) {
    changed = false;
    walk(p.root, loops, propagate);
  }
  auto mark_active = [&](Node& n, const std::vector<int>&) {
    if (n.kind != Node::KernelCall || !n.backward) return;
    const Op& op = p.body.ops[n.op];
    if (n.storage == Node::InPlace) {
      n.active = active[op.in[0]] || active[update_rhs(op)];
      return;
    }
    for (int k = 0; k < op.n_in; ++k) n.active |= active[op.in[k]] != 0;
  };
  walk(p.root, loops, mark_active);

  std::vector<std::vector<char>> written(p.loop_count,
                                         std::vector<char>(slots, 0));
  auto mark_written = [&](Node& n, const std::vector<int>& enclosing) {
    const auto write = [&](int s) {
      for (int loop : enclosing) written[loop][s] = 1;
    };
    switch (n.kind) {
      case Node::KernelCall: {
        const Op& op = p.body.ops[n.op];
        if (n.storage == Node::InPlace) {
          write(op.in[0]);
        } else {
          write(op.out);
          if (op.out2 >= 0) write(op.out2);
        }
        break;
      }
      case Node::Alias:
        write(n.dst);
        break;
      case Node::For:
        write(n.iterator);
        written[n.loop_index][n.iterator] = 1;
        break;
      default:
        break;
    }
  };
  walk(p.root, loops, mark_written);

  // A call is invariant in loop L (at depth d among its enclosing loops) when
  // every input keeps one value for the whole of one entry into L. An input
  // qualifies when no node in L writes it, or when its reaching write W in L
  // has that property:
  //   - W is the last writer before the read in pre-order and dominates the
  //     read, so the read sees W's value from the same iteration and never a
  //     value from before the entry. W's region is the rest of its enclosing
  //     sequences up to the nearest If arm or loop body; a While condition
  //     block also dominates the loop body.
  //   - No loop that contains the read but not W writes the slot, so no
  //     other write can reach the read through that loop's back edge.
  //   - W is itself invariant in L: a cached call (invariant_loop at depth d
  //     or shallower) or an alias of such a value.
  // Other writes of the slot elsewhere in L cannot reach the read. Nodes are
  // visited in pre-order and a dominating writer precedes its reader, so one
  // pass decides every chain. The cache in execute_kernel fills when a call
  // is first reached, so nothing runs earlier than in the source order, and
  // an active call still records its own adjoint and reverse call.
  std::vector<int64_t> subtree;  // node count per pre-order index
  const auto measure = [&](const auto& self, const Node& n) -> int64_t {
    const size_t at = subtree.size();
    subtree.push_back(1);
    int64_t total = 1;
    for (const auto& c : n.children) total += self(self, c);
    subtree[at] = total;
    return total;
  };
  measure(measure, p.root);
  struct Writer {
    int64_t pre = -1, region_end = -1;
    int depth = -1;  // invariant in enclosing loops from this depth on
  };
  std::vector<Writer> last_writer(slots);
  std::vector<int64_t> loop_pre(p.loop_count, -1);
  std::vector<char> repeats(p.loop_count, 1);
  std::vector<int> enclosing;
  int64_t next_pre = 0;
  const auto slot_invariant = [&](int s, size_t d, int64_t pre) {
    const int loop = enclosing[d];
    if (!written[loop][s]) return true;
    // L's subtree is contiguous in pre-order and contains the reader, so a
    // last writer after L's own position lies inside L.
    const Writer& w = last_writer[s];
    if (w.pre <= loop_pre[loop] || pre >= w.region_end || w.depth < 0 ||
        static_cast<size_t>(w.depth) > d)
      return false;
    // The outermost loop that contains the read but not W; inner ones write
    // a subset of its slots.
    for (size_t e = d + 1; e < enclosing.size(); ++e)
      if (loop_pre[enclosing[e]] > w.pre) return !written[enclosing[e]][s];
    return true;
  };
  const auto invariant_depth = [&](const int* in, int n_in, int64_t pre) {
    for (size_t d = 0; d < enclosing.size(); ++d) {
      bool varies = false;
      for (int k = 0; k < n_in && !varies; ++k)
        varies = !slot_invariant(in[k], d, pre);
      if (!varies) return static_cast<int>(d);
    }
    return -1;
  };
  // The outermost loop that writes none of the inputs: the rule before
  // transitive invariance.
  const auto unwritten_depth = [&](const int* in, int n_in) {
    for (size_t d = 0; d < enclosing.size(); ++d)
      if (std::none_of(in, in + n_in,
                       [&](int s) { return written[enclosing[d]][s] != 0; }))
        return static_cast<int>(d);
    return -1;
  };
  const auto cacheable = [&](const Node& n) {
    const Op& op = p.body.ops[n.op];
    if (n.storage == Node::InPlace || is_effectful_op(op.opcode)) return false;
    if (!n.active) return true;
    // Cache only a stateless primal. Each source execution still gets its
    // own adjoint and reverse call, preserving the order of contributions
    // to shared inputs. Stateful/scratch-bearing kernels keep full calls.
    const Kernel* k = find_kernel(op.opcode);
    return !(op.out2 >= 0 || op.dyn_lengths || n.kernel_scratch || !k ||
             k->make_state || n.forward != k->forward ||
             n.backward != k->backward);
  };
  const auto mark_invariant = [&](const auto& self, Node& n,
                                  int64_t region_end) -> void {
    const int64_t pre = next_pre++;
    const auto record = [&](int s, int depth) {
      last_writer[s] = Writer{pre, region_end, depth};
    };
    switch (n.kind) {
      case Node::KernelCall: {
        const Op& op = p.body.ops[n.op];
        if (n.storage == Node::InPlace) {
          record(op.in[0], -1);
          break;
        }
        const int depth =
            cacheable(n) ? invariant_depth(op.in, op.n_in, pre) : -1;
        // The cache can hit only if a loop between the invariant loop and
        // the call repeats. Below one-trip loops alone the call already runs
        // once per entry, so readers may rely on it without a cache.
        // An active gather whose input comes from a dominating invariant
        // write is not cached at that depth, so that it keeps its fast
        // replay (replays_as_gather). It caches only where it did before,
        // with every input unwritten in the loop. Its output still counts as
        // invariant for later readers at the full depth.
        const int cache_depth =
            depth >= 0 && n.active && replays_as_gather(n, op)
                ? unwritten_depth(op.in, op.n_in)
                : depth;
        if (cache_depth >= 0 &&
            std::any_of(enclosing.begin() + cache_depth, enclosing.end(),
                        [&](int loop) { return repeats[loop]; }))
          n.invariant_loop = enclosing[cache_depth];
        record(op.out, depth);
        if (op.out2 >= 0) record(op.out2, depth);
        break;
      }
      case Node::Alias:
        record(n.dst, invariant_depth(&n.src, 1, pre));
        break;
      case Node::For:
        record(n.iterator, -1);
        break;
      default:
        break;
    }
    const auto child_end = [&] { return next_pre + subtree[next_pre]; };
    switch (n.kind) {
      case Node::Sequence:
        for (auto& c : n.children) self(self, c, region_end);
        break;
      case Node::If:
        for (auto& c : n.children) self(self, c, child_end());
        break;
      case Node::For:
      case Node::While: {
        const int64_t end = pre + subtree[pre];
        loop_pre[n.loop_index] = pre;
        // A For whose bounds are one slot runs exactly one trip.
        repeats[n.loop_index] = n.kind == Node::While || n.lower != n.upper;
        enclosing.push_back(n.loop_index);
        for (size_t i = 0; i < n.children.size(); ++i)
          self(self, n.children[i],
               n.kind == Node::While && i == 0 ? end : child_end());
        enclosing.pop_back();
        break;
      }
      default:
        for (auto& c : n.children) self(self, c, child_end());
        break;
    }
  };
  mark_invariant(mark_invariant, p.root, subtree[0]);

  p.site_count = 0;
  auto renumber = [&](Node& n, const std::vector<int>&) {
    if (n.kind == Node::KernelCall)
      n.site = static_cast<uint32_t>(p.site_count++);
  };
  walk(p.root, loops, renumber);

  std::vector<char> inplace_base(slots, 0), active_reader(slots, 0),
      primal_reader(slots, 0);
  auto mark_readers = [&](Node& n, const std::vector<int>&) {
    if (n.kind != Node::KernelCall) return;
    const Op& op = p.body.ops[n.op];
    if (n.storage == Node::InPlace) inplace_base[op.in[0]] = 1;
    if (!n.active) return;
    const Kernel* registered = find_kernel(op.opcode);
    const bool canonical = registered && registered->backward &&
                           n.backward == registered->backward &&
                           registered->primal_reads && !op.dyn_lengths;
    n.primal_contract_variant = op.variant;
    n.primal_contract = canonical ? registered->primal_reads : nullptr;
    const BackwardPrimalReads reads =
        canonical ? backward_primal_reads(registered, op.variant)
                  : BackwardPrimalReads{};
    for (int k = 0; k < op.n_in; ++k) {
      active_reader[op.in[k]] = 1;
      if (reads.input(k)) primal_reader[op.in[k]] = 1;
    }
  };
  walk(p.root, loops, mark_readers);

  const auto retained = [&](int s) {
    return uses.alias[s] || uses.target[s] || uses.output[s] ||
           inplace_base[s] || active_reader[s];
  };
  auto classify_transient = [&](Node& n, const std::vector<int>&) {
    if (n.kind == Node::For) {
      if (retained(n.iterator)) return;
      n.storage = Node::Transient;
      n.workspace = p.workspace_size;
      p.workspace_size = add(p.workspace_size, 1);
      return;
    }
    if (n.kind != Node::KernelCall || n.active || n.storage == Node::InPlace)
      return;
    const Op& op = p.body.ops[n.op];
    if (retained(op.out) || (op.out2 >= 0 && retained(op.out2))) return;
    n.storage = Node::Transient;
    n.workspace = p.workspace_size;
    p.workspace_size =
        add(p.workspace_size,
            add(add(length(p, op.out), length(p, op.out2)), n.kernel_scratch));
  };
  walk(p.root, loops, classify_transient);

  // This pilot only moves an active primary output when no historical
  // backward can read it and the call has no adjacent output/scratch whose
  // tape layout would also have to change.  Aliases and externally visible
  // values retain their existing stable-address behavior.
  auto classify_reusable_primal = [&](Node& n, const std::vector<int>&) {
    if (n.kind != Node::KernelCall || !n.active ||
        n.storage != Node::Retained || n.kernel_scratch != 0)
      return;
    const Op& op = p.body.ops[n.op];
    if (op.out2 >= 0 || uses.alias[op.out] || uses.target[op.out] ||
        uses.output[op.out] || inplace_base[op.out] || primal_reader[op.out])
      return;
    const Kernel* registered = find_kernel(op.opcode);
    if (op.dyn_lengths || !registered || !registered->backward ||
        !registered->primal_reads || n.backward != registered->backward ||
        backward_primal_reads(registered, op.variant).output())
      return;
    n.reuse_primal_output = true;
    n.workspace = p.workspace_size;
    p.workspace_size = add(p.workspace_size, length(p, op.out));
  };
  walk(p.root, loops, classify_reusable_primal);
}

// Elementwise, with any operand of length 1 broadcast. A widened scalar
// comparison arrives here as one op. compare_values is in kernel_types.hpp.
void compare_forward(KernelCtx& c) {
  const bool sa = c.in[0].len == 1;
  const bool sb = c.n_in < 2 || c.in[1].len == 1;
  for (int64_t i = 0; i < c.out.len; ++i) {
    const double a = c.in[0].data[sa ? 0 : i];
    const double b = c.n_in > 1 ? c.in[1].data[sb ? 0 : i] : 0;
    c.out.data[i] = compare_values(c.variant, a, b) ? 1 : 0;
  }
}
// The scalar case of compare_forward. A one-input comparison reads zero as
// its second operand, as compare_forward does.
const double kCompareZero = 0.0;
bool compare_fwd_micro(const KernelCtx& c, FwdMicro& m) {
  if (c.out.len != 1 || c.in[0].len != 1 || c.variant >= kCompareVariantCount)
    return false;
  if (c.n_in == 2) {
    if (c.in[1].len != 1) return false;
    m.b = c.in[1].data;
  } else if (c.n_in == 1) {
    m.b = &kCompareZero;
  } else {
    return false;
  }
  m.out = c.out.data;
  m.a = c.in[0].data;
  m.kind = kFwdCompare;
  m.aux = c.variant;
  return true;
}
// `cond ? a : b` over values that are already computed; any operand of
// length 1 is broadcast. Stan's ternary returns the chosen operand itself,
// so the backward adds each lane's adjoint to the taken arm only. The
// untaken arm is never touched, so a NaN or infinite adjoint or value
// there cannot reach it. A broadcast arm receives its lanes one at a time
// in descending order, as the reverse sweep over N scalar selects (or
// over Stan's tape for an unrolled loop) adds them.
void select_forward(KernelCtx& c) {
  const bool sc = c.in[0].len == 1, sa = c.in[1].len == 1,
             sb = c.in[2].len == 1;
  for (int64_t i = 0; i < c.out.len; ++i)
    c.out.data[i] = c.in[0].data[sc ? 0 : i] != 0 ? c.in[1].data[sa ? 0 : i]
                                                  : c.in[2].data[sb ? 0 : i];
}
void select_backward(KernelCtx& c) {
  double* adj_a = c.in_adj[1].data;
  double* adj_b = c.in_adj[2].data;
  if (!adj_a && !adj_b) return;
  const int64_t n = c.out.len;
  const double* dout = n == 1 ? &c.out_adj : c.out_adj_vec.data;
  const bool sc = c.in[0].len == 1, sa = c.in[1].len == 1,
             sb = c.in[2].len == 1;
  for (int64_t i = n; i-- > 0;) {
    if (c.in[0].data[sc ? 0 : i] != 0) {
      if (adj_a) adj_a[sa ? 0 : i] += dout[i];
    } else if (adj_b) {
      adj_b[sb ? 0 : i] += dout[i];
    }
  }
}
// The backward reads the condition and no other value.
constexpr BackwardPrimalReads select_backward_reads(uint8_t variant) {
  (void)variant;
  return BackwardPrimalReads{0x1u, 0};
}
int64_t integer(double x) {
  if (!std::isfinite(x) || std::trunc(x) != x ||
      x < std::numeric_limits<int32_t>::min() ||
      x > std::numeric_limits<int32_t>::max())
    throw std::domain_error("integer arithmetic exceeds Stan integer range");
  return static_cast<int64_t>(x);
}
void int_forward(KernelCtx& c) {
  const int a = static_cast<int>(integer(c.in[0].data[0]));
  const int b = c.n_in > 1 ? static_cast<int>(integer(c.in[1].data[0])) : 0;
  static constexpr IntOp kOps[] = {IntOp::Add, IntOp::Sub, IntOp::Mul,
                                   IntOp::Div, IntOp::Mod};
  if (c.variant == 5)
    c.out.data[0] = int_negate(a);
  else if (c.variant < 5)
    c.out.data[0] = int_arith(kOps[c.variant], a, b);
  else
    throw std::logic_error("invalid integer arithmetic variant");
}

// The tail past the logical extent is never read; zero keeps it defined.
void linspaced_int_forward(KernelCtx& c) {
  const std::vector<int> values = stan::math::linspaced_int_array(
      static_cast<int>(integer(c.in[0].data[0])),
      static_cast<int>(integer(c.in[1].data[0])),
      static_cast<int>(integer(c.in[2].data[0])));
  if (static_cast<int64_t>(values.size()) > c.out.len)
    throw std::domain_error("linspaced_int_array extent exceeds capacity");
  std::copy(values.begin(), values.end(), c.out.data);
  std::fill(c.out.data + values.size(), c.out.data + c.out.len, 0.0);
}

[[noreturn]] __attribute__((noinline)) void index_fault(const char* message) {
  throw std::logic_error(message);
}

[[noreturn]] __attribute__((noinline)) void index_fault(const char* what,
                                                        const char* suffix) {
  throw std::logic_error(std::string("invalid ") + what + suffix);
}

[[noreturn]] __attribute__((noinline)) void index_over_capacity(
    const char* what) {
  throw std::out_of_range(std::string(what) + " exceeds capacity");
}

[[noreturn]] __attribute__((noinline)) void index_out_of_range() {
  throw std::out_of_range("structured index out of range");
}

// Stan's error for a labeled selector, else the generic one.
[[noreturn]] __attribute__((noinline)) void index_out_of_range(
    const DynamicIndexSpec::Axis& axis, double raw, int64_t extent) {
  if (axis.label && std::isfinite(raw) && std::trunc(raw) == raw &&
      std::fabs(raw) <= std::numeric_limits<int32_t>::max() &&
      extent <= std::numeric_limits<int32_t>::max())
    throw std::out_of_range(index_out_of_range_message(
        axis.label, extent, static_cast<int64_t>(raw)));
  index_out_of_range();
}

const Desc& index_input(const KernelCtx& c, int input, const char* what) {
  if (input < 0 || input >= c.n_in) index_fault(what, " input");
  return c.in[input];
}

int64_t index_integer(const KernelCtx& c, int input, int64_t offset,
                      int64_t upper, const char* what) {
  const Desc& values = index_input(c, input, what);
  if (offset < 0 || offset >= values.len) index_fault(what, " offset");
  const double raw = values.data[offset];
  if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 0 ||
      raw > static_cast<double>(upper))
    index_over_capacity(what);
  return static_cast<int64_t>(raw);
}

int64_t logical_axis_extent(const DynamicIndexSpec::Axis& axis,
                            const KernelCtx& c) {
  return axis.extent_input_offset < 0
             ? axis.extent
             : index_integer(c, axis.extent_input, axis.extent_input_offset,
                             axis.extent, "dynamic index logical extent");
}

int64_t dynamic_axis_count(const DynamicIndexSpec::Axis& axis,
                           const KernelCtx& c) {
  if (axis.count_input_offset < 0) return axis.count;
  const int64_t upper = axis.kind == DynamicIndexSpec::Axis::Range
                            ? std::numeric_limits<int32_t>::max()
                            : axis.count;
  int64_t count = index_integer(c, axis.count_input, axis.count_input_offset,
                                upper, "dynamic index count");
  if (axis.kind == DynamicIndexSpec::Axis::Range) {
    const Desc& selector =
        index_input(c, axis.selector_input, "dynamic range start");
    if (axis.input_offset < 0 || axis.input_offset >= selector.len)
      index_fault("invalid dynamic range start offset");
    const double first = selector.data[axis.input_offset];
    if (!std::isfinite(first) || std::trunc(first) != first || first < 1 ||
        first > std::numeric_limits<int32_t>::max())
      throw std::domain_error("dynamic range start is not an integer");
    count = std::max<int64_t>(0, count - static_cast<int64_t>(first) + 1);
  }
  if (count < 0 || count > axis.count)
    throw std::out_of_range("dynamic index count " + std::to_string(count) +
                            " exceeds capacity " + std::to_string(axis.count));
  return count;
}

struct IndexRuntime {
  struct Axis {
    int64_t extent = 0;
    int64_t count = 0;
    int64_t stride = 0;
    const double* selector = nullptr;
  };
  // Stan indices are normally low-dimensional. Keep their validation state
  // inline, while retaining arbitrary-rank support with one heap block.
  static constexpr size_t inline_dimensions = 8;

  explicit IndexRuntime(size_t dimensions) {
    if (dimensions > inline_dimensions) {
      heap_.reset(new Axis[dimensions]);
      axes = heap_.get();
    } else {
      axes = inline_.data();
    }
  }
  IndexRuntime(const IndexRuntime&) = delete;
  IndexRuntime& operator=(const IndexRuntime&) = delete;
  IndexRuntime(IndexRuntime&& other) noexcept
      : inline_(other.inline_),
        heap_(std::move(other.heap_)),
        selected(other.selected) {
    axes = heap_ ? heap_.get() : inline_.data();
  }

 private:
  std::array<Axis, inline_dimensions> inline_;
  std::unique_ptr<Axis[]> heap_;

 public:
  Axis* axes = nullptr;
  int64_t selected = 1;
};

int64_t selected_position(const DynamicIndexSpec& p,
                          const IndexRuntime& runtime, int64_t linear) {
  int64_t result = 0;
  const auto consume = [&](size_t dim, int64_t& q) {
    const auto& axis = p.axes[dim];
    const IndexRuntime::Axis& state = runtime.axes[dim];
    const int64_t ordinal = q % state.count;
    q /= state.count;
    double raw;
    switch (axis.kind) {
      case DynamicIndexSpec::Axis::All:
        raw = static_cast<double>(ordinal + 1);
        break;
      case DynamicIndexSpec::Axis::Single:
        raw = state.selector[axis.input_offset];
        break;
      case DynamicIndexSpec::Axis::Multi:
        raw = state.selector[axis.input_offset + ordinal];
        break;
      case DynamicIndexSpec::Axis::Range:
        raw = state.selector[axis.input_offset] + static_cast<double>(ordinal);
        break;
      default:
        index_fault("invalid index selector");
    }
    if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1 ||
        raw > static_cast<double>(state.extent))
      index_out_of_range(axis, raw, state.extent);
    result += (static_cast<int64_t>(raw) - 1) * state.stride;
  };
  const size_t outer = p.axes.size() - (p.matrix_leaf ? 2 : 0);
  if (p.matrix_leaf) {
    consume(outer, linear);
    consume(outer + 1, linear);
  }
  for (size_t d = outer; d-- > 0;) consume(d, linear);
  return result;
}
IndexRuntime validate_index(const DynamicIndexSpec& p, const KernelCtx& c,
                            bool update) {
  const IndexInputLayout layout = require_index_input_layout(p, update);
  if (c.n_in != layout.expected || (p.matrix_leaf && p.axes.size() < 2))
    index_fault("invalid structured index descriptor");
  const auto validate_selector_input = [&](int input, const char* what) {
    if (input < 1 || input >= layout.selector_end) index_fault(what, " input");
  };
  IndexRuntime runtime(p.axes.size());
  int64_t capacity = 1, logical_size = 1;
  for (size_t dim = 0; dim < p.axes.size(); ++dim) {
    const auto& axis = p.axes[dim];
    if (axis.kind != DynamicIndexSpec::Axis::All)
      validate_selector_input(axis.selector_input, "structured selector");
    if (axis.count_input_offset >= 0)
      validate_selector_input(axis.count_input, "dynamic index count");
    if (axis.extent_input_offset >= 0)
      validate_selector_input(axis.extent_input,
                              "dynamic index logical extent");
    const int64_t logical_extent = logical_axis_extent(axis, c);
    runtime.axes[dim].extent = logical_extent;
    const int64_t count = dynamic_axis_count(axis, c);
    runtime.axes[dim].count = count;
    runtime.selected = mul(runtime.selected, count);
    capacity = mul(capacity, axis.extent);
    logical_size = mul(logical_size, logical_extent);
    if (axis.stride < 0 ||
        (axis.kind != DynamicIndexSpec::Axis::All && axis.input_offset < 0))
      index_fault("invalid structured index offset");
    const int64_t width =
        axis.kind == DynamicIndexSpec::Axis::All     ? 0
        : axis.kind == DynamicIndexSpec::Axis::Multi ? axis.count
        : axis.kind == DynamicIndexSpec::Axis::Range &&
                axis.count_input_offset >= 0 &&
                axis.count_input == axis.selector_input &&
                axis.count_input_offset == axis.input_offset + 1
            ? 2
            : 1;
    const Desc* selector =
        axis.kind == DynamicIndexSpec::Axis::All
            ? nullptr
            : &index_input(c, axis.selector_input, "structured selector");
    runtime.axes[dim].selector = selector ? selector->data : nullptr;
    if ((selector && (axis.input_offset > selector->len ||
                      width > selector->len - axis.input_offset)) ||
        (axis.count_input_offset >= 0 &&
         axis.count_input_offset >=
             index_input(c, axis.count_input, "dynamic index count").len) ||
        (axis.extent_input_offset >= 0 &&
         axis.extent_input_offset >=
             index_input(c, axis.extent_input, "dynamic index logical extent")
                 .len) ||
        (axis.kind == DynamicIndexSpec::Axis::Single && axis.count != 1) ||
        (axis.kind == DynamicIndexSpec::Axis::All && axis.count != axis.extent))
      index_fault("invalid structured index shape");
    if (axis.kind == DynamicIndexSpec::Axis::Range && axis.upfrom) {
      const double lo = selector->data[axis.input_offset];
      if (!std::isfinite(lo) || std::trunc(lo) != lo ||
          std::fabs(lo) > std::numeric_limits<int32_t>::max() ||
          !resolve_range_selector(
               axis.array_axis ? SelectorSite::Array : SelectorSite::Vector,
               logical_extent, static_cast<int64_t>(lo), std::nullopt)
               .ok())
        index_out_of_range();
    }
    // Validate selectors even when a different axis makes the result empty.
    if (axis.kind == DynamicIndexSpec::Axis::All ||
        (axis.kind == DynamicIndexSpec::Axis::Range && count == 0))
      continue;
    const int64_t selector_width =
        axis.kind == DynamicIndexSpec::Axis::Multi ? count : 1;
    for (int64_t j = 0; j < selector_width; ++j) {
      const double raw = selector->data[axis.input_offset + j];
      const double last = axis.kind == DynamicIndexSpec::Axis::Range
                              ? raw + static_cast<double>(count - 1)
                              : raw;
      if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1 ||
          last > logical_extent)
        index_out_of_range(axis, raw, logical_extent);
    }
  }
  const size_t outer = p.axes.size() - (p.matrix_leaf ? 2 : 0);
  int64_t capacity_stride = 1;
  int64_t logical_stride = 1;
  if (p.matrix_leaf) {
    if (p.axes[outer].stride != 1 ||
        p.axes[outer + 1].stride != p.axes[outer].extent)
      index_fault("invalid structured matrix stride");
    runtime.axes[outer].stride = 1;
    runtime.axes[outer + 1].stride = runtime.axes[outer].extent;
    capacity_stride = mul(p.axes[outer].extent, p.axes[outer + 1].extent);
    logical_stride =
        mul(runtime.axes[outer].extent, runtime.axes[outer + 1].extent);
  }
  for (size_t d = outer; d-- > 0;) {
    if (p.axes[d].stride != capacity_stride)
      index_fault("invalid structured array stride");
    runtime.axes[d].stride = logical_stride;
    capacity_stride = mul(capacity_stride, p.axes[d].extent);
    logical_stride = mul(logical_stride, runtime.axes[d].extent);
  }
  if (capacity != c.in[0].len || logical_size > capacity ||
      runtime.selected > p.selected_size ||
      (update
           ? (c.out.len != capacity || c.in[layout.rhs].len != p.selected_size)
           : c.out.len != p.selected_size))
    index_fault("invalid structured index storage");
  return runtime;
}

template <class F>
void selected_positions(const DynamicIndexSpec& p, const IndexRuntime& runtime,
                        F&& f) {
  for (int64_t i = 0; i < runtime.selected; ++i)
    f(i, selected_position(p, runtime, i));
}
// One cell of a matrix or nested array, x[i, j] or a[k][i, j]: every axis a
// fixed Single selector, in the packed layout (all selectors in input 1) or
// the direct one (one input per selector). Prove the whole descriptor first,
// with the checks validate_index makes, and return -1 on any mismatch, so
// that validate_index decides which error a malformed descriptor reports.
// Only then read the selectors, in axis order, with validate_index's check
// and error. With no runtime extent or count, the logical strides that
// validate_index computes equal the descriptor's, so the cell is the sum that
// selected_position computes. Four axes at most; deeper selections take the
// general path.
int64_t fixed_scalar_cell(const DynamicIndexSpec& p, const KernelCtx& c,
                          bool update) {
  const size_t rank = p.axes.size();
  if (rank < 2 || rank > 4) return -1;
  IndexInputLayout layout;
  if (!index_input_layout(p, update, layout) || c.n_in != layout.expected)
    return -1;
  if (update ? c.in[layout.rhs].len != 1 : c.out.len != 1) return -1;
  const size_t outer = rank - (p.matrix_leaf ? 2 : 0);
  int64_t capacity = 1;
  const auto fixed_single = [&](size_t d, int64_t stride) {
    const auto& a = p.axes[d];
    if (a.kind != DynamicIndexSpec::Axis::Single || a.count != 1 ||
        a.stride != stride || a.extent < 0 || a.extent > exact_limit ||
        (a.extent != 0 && capacity > exact_limit / a.extent) ||
        a.count_input_offset >= 0 || a.extent_input_offset >= 0 ||
        a.selector_input < 1 || a.selector_input >= layout.selector_end ||
        a.input_offset < 0 || a.input_offset >= c.in[a.selector_input].len)
      return false;
    capacity *= a.extent;
    return true;
  };
  // A matrix leaf is column-major: stride 1, then the row count. Each array
  // axis has the product of the extents inside it.
  if (p.matrix_leaf && (!fixed_single(outer, 1) ||
                        !fixed_single(outer + 1, p.axes[outer].extent)))
    return -1;
  for (size_t d = outer; d-- > 0;)
    if (!fixed_single(d, capacity)) return -1;
  if (capacity != c.in[0].len || (update && c.out.len != capacity)) return -1;
  int64_t cell = 0;
  for (size_t d = 0; d < rank; ++d) {
    const auto& a = p.axes[d];
    const double raw = c.in[a.selector_input].data[a.input_offset];
    if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1 ||
        raw > static_cast<double>(a.extent))
      index_out_of_range(a, raw, a.extent);
    cell += (static_cast<int64_t>(raw) - 1) * a.stride;
  }
  return cell;
}

// The common vector[i] case needs one bounds check, not an arbitrary-rank
// selection frame. Prove the complete fixed descriptor here; any near miss
// goes through validate_index, including malformed metadata and dynamic sizes.
// Return -1 only for refusal; an invalid runtime selector still throws.
// A scalar cell of a matrix or nested array goes to fixed_scalar_cell.
int64_t fixed_scalar_index(const DynamicIndexSpec& p, const KernelCtx& c,
                           bool update) {
  if (p.selected_size != 1) return -1;
  if (p.matrix_leaf || p.axes.size() != 1)
    return fixed_scalar_cell(p, c, update);
  const auto& a = p.axes[0];
  const int expected = update ? 3 : 2;
  if (c.n_in != expected || (p.input_count != 0 && p.input_count != expected) ||
      p.rhs_input != (update && p.input_count != 0 ? 2 : -1) ||
      a.kind != DynamicIndexSpec::Axis::Single || a.count != 1 ||
      a.stride != 1 || a.extent < 0 || a.extent > exact_limit ||
      a.extent != c.in[0].len || a.selector_input != 1 || a.input_offset < 0 ||
      a.input_offset >= c.in[1].len || a.count_input_offset >= 0 ||
      a.extent_input_offset >= 0 ||
      (update ? (c.out.len != a.extent || c.in[2].len != 1) : c.out.len != 1))
    return -1;
  const double raw = c.in[1].data[a.input_offset];
  if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1 ||
      raw > a.extent)
    index_out_of_range(a, raw, a.extent);
  return static_cast<int64_t>(raw) - 1;
}

// A whole-row read such as x[t] on an array of vectors selects one
// contiguous run. As in fixed_scalar_index, prove the descriptor here and
// check the one selector, or return -1 and leave it to validate_index.
int64_t whole_row_start(const DynamicIndexSpec& p, const KernelCtx& c) {
  IndexInputLayout layout;
  if (p.matrix_leaf || p.axes.size() < 2 ||
      !index_input_layout(p, false, layout) || c.n_in != layout.expected)
    return -1;
  int64_t width = 1;
  for (size_t d = p.axes.size(); d-- > 1;) {
    const auto& a = p.axes[d];
    if (a.kind != DynamicIndexSpec::Axis::All || a.count != a.extent ||
        a.stride != width || a.extent < 0 ||
        (a.extent != 0 && width > exact_limit / a.extent) ||
        a.count_input_offset >= 0 || a.extent_input_offset >= 0)
      return -1;
    width *= a.extent;
  }
  const auto& r = p.axes[0];
  if (r.kind != DynamicIndexSpec::Axis::Single || r.count != 1 ||
      r.stride != width || r.extent < 0 || r.extent > exact_limit ||
      (width != 0 && r.extent > exact_limit / width) ||
      r.count_input_offset >= 0 || r.extent_input_offset >= 0 ||
      r.selector_input < 1 || r.selector_input >= layout.selector_end ||
      r.input_offset < 0 || r.input_offset >= c.in[r.selector_input].len ||
      p.selected_size != width || c.out.len != width ||
      c.in[0].len != r.extent * width)
    return -1;
  const double raw = c.in[r.selector_input].data[r.input_offset];
  if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1 ||
      raw > static_cast<double>(r.extent))
    index_out_of_range(r, raw, r.extent);
  return (static_cast<int64_t>(raw) - 1) * width;
}

// A matrix row or column, m[i] or m[:, j], or a row x[t] of an array of
// vectors: one runtime Single axis and one All axis, so the cells are
// start + k * step. As in fixed_scalar_index, prove the descriptor here and
// check the one selector, or return -1 and leave it to validate_index.
int64_t strided_run_start(const DynamicIndexSpec& p, const KernelCtx& c,
                          int64_t* step) {
  if (p.axes.size() != 2 || c.n_in != 2 ||
      (p.input_count != 0 && p.input_count != 2) || p.rhs_input != -1)
    return -1;
  const auto& inner = p.axes[p.matrix_leaf ? 0 : 1];
  const auto& outer = p.axes[p.matrix_leaf ? 1 : 0];
  if (inner.stride != 1 || outer.stride != inner.extent) return -1;
  const bool single_inner = inner.kind == DynamicIndexSpec::Axis::Single;
  const auto& s = single_inner ? inner : outer;
  const auto& a = single_inner ? outer : inner;
  if (s.kind != DynamicIndexSpec::Axis::Single ||
      a.kind != DynamicIndexSpec::Axis::All || s.count != 1 ||
      a.count != a.extent || s.extent < 0 || a.extent < 0 ||
      s.extent > exact_limit ||
      (a.extent != 0 && s.extent > exact_limit / a.extent) ||
      s.count_input_offset >= 0 || s.extent_input_offset >= 0 ||
      a.count_input_offset >= 0 || a.extent_input_offset >= 0 ||
      s.selector_input != 1 || s.input_offset < 0 ||
      s.input_offset >= c.in[1].len || p.selected_size != a.extent ||
      c.out.len != a.extent || c.in[0].len != s.extent * a.extent)
    return -1;
  const double raw = c.in[1].data[s.input_offset];
  if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1 ||
      raw > static_cast<double>(s.extent))
    index_out_of_range(s, raw, s.extent);
  *step = a.stride;
  return (static_cast<int64_t>(raw) - 1) * s.stride;
}

template <class F>
void index_positions(const DynamicIndexSpec& p, const KernelCtx& c, bool update,
                     F&& f) {
  const int64_t fixed = fixed_scalar_index(p, c, update);
  if (fixed >= 0) {
    f(0, fixed);
    return;
  }
  int64_t step = 0;
  const int64_t start = update ? -1 : strided_run_start(p, c, &step);
  if (start >= 0) {
    for (int64_t i = 0; i < p.selected_size; ++i) f(i, start + i * step);
    return;
  }
  selected_positions(p, validate_index(p, c, update), f);
}

bool static_selection(const DynamicIndexSpec& spec) {
  return std::all_of(spec.axes.begin(), spec.axes.end(), [](const auto& a) {
    return a.count_input_offset < 0 && a.extent_input_offset < 0;
  });
}

int64_t scalar_index_forward(KernelCtx& c) {
  const auto& p = *static_cast<const DynamicIndexSpec*>(c.udata);
  const int64_t fixed = fixed_scalar_index(p, c, false);
  if (fixed >= 0) {
    c.out.data[0] = c.in[0].data[fixed];
    return fixed;
  }
  const IndexRuntime runtime = validate_index(p, c, false);
  if (p.selected_size != 1 || c.out.len != 1 || runtime.selected > 1)
    throw std::logic_error("invalid compact scalar index shape");
  c.out.data[0] = 0.0;
  if (runtime.selected == 0) return -1;
  const int64_t position = selected_position(p, runtime, 0);
  c.out.data[0] = c.in[0].data[position];
  return position;
}
void index_forward(KernelCtx& c) {
  const auto& p = *static_cast<const DynamicIndexSpec*>(c.udata);
  if (p.selected_size == 1 && c.out.len == 1) {
    (void)scalar_index_forward(c);
    return;
  }
  int64_t step = 0;
  const int64_t start = strided_run_start(p, c, &step);
  if (start >= 0) {
    for (int64_t i = 0; i < p.selected_size; ++i)
      c.out.data[i] = c.in[0].data[start + i * step];
    return;
  }
  const IndexRuntime runtime = validate_index(p, c, false);
  std::fill(c.out.data, c.out.data + c.out.len, 0.0);
  selected_positions(p, runtime, [&](int64_t i, int64_t at) {
    c.out.data[i] = c.in[0].data[at];
  });
}
void index_backward(KernelCtx& c) {
  if (!c.in_adj[0].data) return;
  const auto& p = *static_cast<const DynamicIndexSpec*>(c.udata);
  const int64_t fixed = fixed_scalar_index(p, c, false);
  if (fixed >= 0) {
    c.in_adj[0].data[fixed] += c.out_adj_vec.data[0];
    return;
  }
  const int64_t row = whole_row_start(p, c);
  if (row >= 0) {
    double* adj = c.in_adj[0].data + row;
    for (int64_t i = 0; i < p.selected_size; ++i)
      adj[i] += c.out_adj_vec.data[i];
    return;
  }
  int64_t step = 0;
  const int64_t start = strided_run_start(p, c, &step);
  if (start >= 0) {
    for (int64_t i = 0; i < p.selected_size; ++i)
      c.in_adj[0].data[start + i * step] += c.out_adj_vec.data[i];
    return;
  }
  const IndexRuntime runtime = validate_index(p, c, false);
  selected_positions(p, runtime, [&](int64_t i, int64_t at) {
    c.in_adj[0].data[at] += c.out_adj_vec.data[i];
  });
}
void set_index_forward(KernelCtx& c) {
  const auto& p = *static_cast<const DynamicIndexSpec*>(c.udata);
  const IndexInputLayout layout = require_index_input_layout(p, true);
  const IndexRuntime runtime = validate_index(p, c, true);
  std::copy_n(c.in[0].data, c.in[0].len, c.out.data);
  const bool may_repeat = !index_selection_is_ordered_unique(p);
  if (may_repeat) std::fill(c.scratch, c.scratch + c.in[0].len, -1.0);
  selected_positions(p, runtime, [&](int64_t i, int64_t at) {
    c.out.data[at] = c.in[layout.rhs].data[i];
    if (may_repeat) c.scratch[at] = static_cast<double>(i);
  });
}
void set_index_backward(KernelCtx& c) {
  const auto& p = *static_cast<const DynamicIndexSpec*>(c.udata);
  const IndexInputLayout layout = require_index_input_layout(p, true);
  if (c.n_in != layout.expected)
    throw std::logic_error("invalid structured index descriptor");
  if (index_selection_is_ordered_unique(p)) {
    const IndexRuntime runtime = validate_index(p, c, true);
    int64_t selected = 0;
    int64_t selected_at =
        runtime.selected > 0 ? selected_position(p, runtime, 0) : -1;
    for (int64_t i = 0; i < c.out.len; ++i) {
      if (selected < runtime.selected && i == selected_at) {
        if (c.in_adj[layout.rhs].data)
          c.in_adj[layout.rhs].data[selected] += c.out_adj_vec.data[i];
        ++selected;
        if (selected < runtime.selected)
          selected_at = selected_position(p, runtime, selected);
      } else if (c.in_adj[0].data) {
        c.in_adj[0].data[i] += c.out_adj_vec.data[i];
      }
    }
    if (selected != runtime.selected)
      throw std::logic_error("unordered structured index selection");
    return;
  }
  for (int64_t i = 0; i < c.out.len; ++i) {
    const int64_t selected = static_cast<int64_t>(c.scratch[i]);
    if (selected < 0) {
      if (c.in_adj[0].data) c.in_adj[0].data[i] += c.out_adj_vec.data[i];
    } else if (c.in_adj[layout.rhs].data) {
      c.in_adj[layout.rhs].data[selected] += c.out_adj_vec.data[i];
    }
  }
}
int64_t set_index_scratch(const Op& op, const Slot* slots) {
  const auto& p = *static_cast<const DynamicIndexSpec*>(op.udata);
  return index_selection_is_ordered_unique(p) ? 0 : slots[op.in[0]].len;
}

// The OP_LOOP engine is the StanLIR lowering in stanlir_lower_loop.cpp.
KernelState* make_loop_state(const Op& op, const Slot* slots) {
  return ir::make_stanlir_loop_state(op, slots);
}
}  // namespace

int64_t index_read_positions(const DynamicIndexSpec& spec, const KernelCtx& c,
                             double* positions, int64_t stride) {
  int64_t n = 0;
  index_positions(spec, c, false, [&](int64_t i, int64_t at) {
    positions[i * stride] = static_cast<double>(at);
    n = i + 1;
  });
  return n;
}

int64_t index_update_positions(const DynamicIndexSpec& spec, const KernelCtx& c,
                               double* positions, int64_t stride) {
  int64_t n = 0;
  index_positions(spec, c, true, [&](int64_t i, int64_t at) {
    positions[i * stride] = static_cast<double>(at);
    n = i + 1;
  });
  return n;
}

bool builtin_scalar_call(uint16_t opcode, void (*forward)(KernelCtx&),
                         void (*backward)(KernelCtx&)) {
  switch (opcode) {
    case OP_SELECT:
      return forward == select_forward && backward == select_backward;
    case OP_COMPARE:
      return forward == compare_forward && backward == nullptr;
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_NEG: {
      const Kernel* k = find_kernel(opcode);
      return k && k->fwd_micro && k->cached_micro &&
             forward == k->fwd_micro_forward &&
             backward == k->cached_micro_backward;
    }
    default:
      return false;
  }
}

bool index_selection_static(const DynamicIndexSpec& spec) {
  return static_selection(spec);
}

namespace {
// The positions of a static selection, in output order, without checks. Its
// logical extents are the fixed capacities, so its strides are the spec's
// own (validate_index proves that they match). The axes are walked as
// selected_position consumes them, the first one fastest, with an odometer
// instead of a division per axis and element.
template <class F>
int64_t trusted_positions(const DynamicIndexSpec& p, const KernelCtx& c,
                          F&& f) {
  const size_t rank = p.axes.size();
  constexpr size_t kInline = 8;
  size_t order_inline[kInline];
  int64_t at_inline[kInline];
  std::unique_ptr<size_t[]> order_heap;
  std::unique_ptr<int64_t[]> at_heap;
  size_t* order = order_inline;
  int64_t* at = at_inline;
  if (rank > kInline) {
    order_heap.reset(new size_t[rank]);
    at_heap.reset(new int64_t[rank]);
    order = order_heap.get();
    at = at_heap.get();
  }
  const size_t outer = rank - (p.matrix_leaf ? 2 : 0);
  size_t k = 0;
  if (p.matrix_leaf) {
    order[k++] = outer;
    order[k++] = outer + 1;
  }
  for (size_t d = outer; d-- > 0;) order[k++] = d;
  const auto offset = [&](size_t d, int64_t ordinal) -> int64_t {
    const auto& axis = p.axes[d];
    const double* selector =
        axis.kind == DynamicIndexSpec::Axis::All
            ? nullptr
            : c.in[axis.selector_input].data + axis.input_offset;
    int64_t index = 0;
    switch (axis.kind) {
      case DynamicIndexSpec::Axis::All:
        index = ordinal;
        break;
      case DynamicIndexSpec::Axis::Single:
        index = static_cast<int64_t>(selector[0]) - 1;
        break;
      case DynamicIndexSpec::Axis::Multi:
        index = static_cast<int64_t>(selector[ordinal]) - 1;
        break;
      case DynamicIndexSpec::Axis::Range:
        index = static_cast<int64_t>(selector[0]) - 1 + ordinal;
        break;
    }
    return index * axis.stride;
  };
  int64_t selected = 1, position = 0;
  for (size_t d = 0; d < rank; ++d) {
    selected *= p.axes[d].count;
    at[d] = 0;
  }
  if (selected == 0) return 0;
  for (size_t d = 0; d < rank; ++d) position += offset(d, 0);
  for (int64_t i = 0;;) {
    f(i, position);
    if (++i == selected) break;
    for (size_t j = 0; j < rank; ++j) {
      const size_t d = order[j];
      const int64_t before = offset(d, at[d]);
      if (++at[d] < p.axes[d].count) {
        position += offset(d, at[d]) - before;
        break;
      }
      at[d] = 0;
      position += offset(d, 0) - before;
    }
  }
  return selected;
}
}  // namespace

int64_t index_trusted_positions(const DynamicIndexSpec& spec,
                                const KernelCtx& c, double* positions,
                                int64_t stride) {
  return trusted_positions(spec, c, [&](int64_t i, int64_t at) {
    positions[i * stride] = static_cast<double>(at);
  });
}

void index_trusted_read(KernelCtx& c) {
  const auto& p = *static_cast<const DynamicIndexSpec*>(c.udata);
  const double* in = c.in[0].data;
  double* out = c.out.data;
  const int64_t selected = trusted_positions(
      p, c, [&](int64_t i, int64_t position) { out[i] = in[position]; });
  std::fill(out + selected, out + c.out.len, 0.0);
}

void label_dynamic_index(DynamicIndexSpec& spec, int leaf_rank,
                         size_t selectors) {
  using Axis = DynamicIndexSpec::Axis;
  const size_t outer = spec.axes.size() - static_cast<size_t>(leaf_rank);
  for (size_t d = 0; d < spec.axes.size() && d < selectors; ++d) {
    Axis& axis = spec.axes[d];
    if (axis.kind == Axis::Multi) {
      axis.label = d < outer        ? "array[..., ...] index"
                   : leaf_rank == 1 ? "vector[multi] indexing"
                                    : nullptr;
      continue;
    }
    if (axis.kind != Axis::Single) continue;
    if (d < outer || leaf_rank == 0) {
      axis.label = "array[uni, ...] index";
    } else if (leaf_rank == 1) {
      axis.label = "vector[uni] indexing";
    } else if (d == outer) {
      const Axis::Kind column = spec.axes[outer + 1].kind;
      axis.label = column == Axis::All      ? "matrix[uni] indexing"
                   : column == Axis::Single ? "matrix[uni,uni] row indexing"
                                            : nullptr;
    } else {
      const Axis::Kind row = spec.axes[outer].kind;
      axis.label = row == Axis::Single  ? "matrix[uni,uni] column indexing"
                   : row != Axis::Multi ? "matrix[..., uni] column indexing"
                                        : nullptr;
    }
  }
}

void StructuredLoop::prepare() {
  initial_size = 0;
  for (auto& s : body.slots) {
    if (s.len < 0) throw std::invalid_argument("negative structured slot");
    s.offset = initial_size;
    initial_size = add(initial_size, s.len);
  }
  for (const auto& f : fills) {
    slot(*this, f.first);
    if (static_cast<int64_t>(f.second.size()) != body.slots[f.first].len)
      throw std::invalid_argument("structured fill size mismatch");
  }
  for (const auto& in : imports) {
    slot(*this, in.slot);
    if (in.input < 0 || in.input >= 6 || in.offset < 0)
      throw std::invalid_argument("invalid structured import");
  }
  for (int s : outputs) slot(*this, s);
  node_count = site_count = loop_count = 0;
  workspace_size = 0;
  std::vector<char> out_seen(body.slots.size(), 0);
  prepare_node(*this, root, 0, 0, out_seen);
  classify(*this);
  body.compact_idata();
  std::function<bool(const Node&)> find_outer = [&](const Node& n) -> bool {
    switch (n.kind) {
      case Node::For:
      case Node::While:
        outer_loop_index = n.loop_index;
        return true;
      case Node::Sequence:
        for (const auto& c : n.children)
          if (find_outer(c)) return true;
        return false;
      case Node::If:
        return find_outer(n.children[0]) || find_outer(n.children[1]);
      default:
        return false;
    }
  };
  find_outer(root);
}

void structured_loop_forward(KernelCtx& ctx) { ir::stanlir_loop_forward(ctx); }
void structured_loop_backward(KernelCtx& ctx) {
  ir::stanlir_loop_backward(ctx);
}

void register_structured_loop_kernel() {
  register_kernel(OP_LOOP, {structured_loop_forward, structured_loop_backward,
                            nullptr, make_loop_state});
  register_kernel(OP_COMPARE,
                  with_fwd_micro(Kernel{compare_forward, nullptr, nullptr},
                                 compare_fwd_micro));
  register_kernel(OP_INT_ARITH, {int_forward, nullptr, nullptr});
  register_kernel(OP_SELECT,
                  Kernel{select_forward, select_backward, nullptr, nullptr,
                         select_backward_reads, "closed form"});
  register_kernel(OP_LINSPACED_INT_DYNAMIC,
                  {linspaced_int_forward, nullptr, nullptr});
  register_kernel(OP_INDEX_DYNAMIC, {index_forward, index_backward, nullptr,
                                     nullptr, backward_reads_inputs_only});
  register_kernel(OP_SET_INDEX_DYNAMIC,
                  {set_index_forward, set_index_backward, set_index_scratch});
}
}  // namespace stanli
