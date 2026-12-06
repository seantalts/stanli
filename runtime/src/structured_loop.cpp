#include <stanli/builtin_registry.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/structured_loop.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/rejection.hpp>
#include <stan/math/prim/fun/linspaced_int_array.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#elif defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

namespace stanli {
namespace {

void release_freed_memory_to_os() {
#if defined(__APPLE__)
  malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__linux__) && defined(__GLIBC__)
  malloc_trim(0);
#endif
}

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

bool selected_cells_constant(const std::vector<uint8_t>& cells,
                             const DynamicIndexSpec& spec, const KernelCtx& c) {
  const int64_t fixed = fixed_scalar_index(spec, c, false);
  if (fixed >= 0) return cells[static_cast<size_t>(fixed)] != 0;
  const IndexRuntime runtime = validate_index(spec, c, false);
  // Capacity padding is not covered by the selection proof.
  if (runtime.selected != c.out.len) return false;
  bool constant = true;
  selected_positions(spec, runtime, [&](int64_t, int64_t at) {
    constant = constant && cells[static_cast<size_t>(at)];
  });
  return constant;
}

bool single_selection(const DynamicIndexSpec& spec) {
  return spec.selected_size == 1 &&
         std::all_of(spec.axes.begin(), spec.axes.end(), [](const auto& a) {
           return a.kind == DynamicIndexSpec::Axis::Single && a.count == 1 &&
                  a.count_input_offset < 0 && a.extent_input_offset < 0;
         });
}

// For a single_selection whose successful first use proved immutable
// descriptor/slot geometry. Fixed Single axes have logical strides equal to
// physical strides. Check live selectors in the validator's original axis
// order; its capacity proof bounds this exact integer sum.
int64_t prepared_position(const DynamicIndexSpec& spec,
                          const KernelCtx& context) {
  int64_t position = 0;
  for (const auto& a : spec.axes) {
    const double raw = context.in[a.selector_input].data[a.input_offset];
    if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1 ||
        raw > static_cast<double>(a.extent))
      index_out_of_range(a, raw, a.extent);
    position += (static_cast<int64_t>(raw) - 1) * a.stride;
  }
  return position;
}

void prepared_index_read(const DynamicIndexSpec& spec, KernelCtx& context) {
  context.out.data[0] = context.in[0].data[prepared_position(spec, context)];
}

bool static_selection(const DynamicIndexSpec& spec) {
  return std::all_of(spec.axes.begin(), spec.axes.end(), [](const auto& a) {
    return a.count_input_offset < 0 && a.extent_input_offset < 0;
  });
}

// index_positions for a static_selection whose successful first use proved
// its geometry, so only the selector values need checking.
template <class F>
void prepared_positions(const DynamicIndexSpec& p, const KernelCtx& c, F&& f) {
  IndexRuntime runtime(p.axes.size());
  for (size_t d = 0; d < p.axes.size(); ++d) {
    const auto& axis = p.axes[d];
    auto& state = runtime.axes[d];
    state.extent = axis.extent;
    state.count = axis.count;
    state.stride = axis.stride;
    runtime.selected *= axis.count;
    if (axis.kind == DynamicIndexSpec::Axis::All) continue;
    state.selector = c.in[axis.selector_input].data;
    if (axis.kind == DynamicIndexSpec::Axis::Range && axis.count == 0) continue;
    const int64_t width =
        axis.kind == DynamicIndexSpec::Axis::Multi ? axis.count : 1;
    for (int64_t j = 0; j < width; ++j) {
      const double raw = state.selector[axis.input_offset + j];
      const double last = axis.kind == DynamicIndexSpec::Axis::Range
                              ? raw + static_cast<double>(axis.count - 1)
                              : raw;
      if (!std::isfinite(raw) || std::trunc(raw) != raw || raw < 1 ||
          last > static_cast<double>(axis.extent))
        index_out_of_range(axis, raw, axis.extent);
    }
  }
  selected_positions(p, runtime, f);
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

struct ArenaSnapshot {
  struct Range {
    const double* base;
    size_t used;
    size_t offset;
  };
  // Sorted by base: remap does a binary search, since a compact snapshot can
  // hold many disjoint ranges rather than one per arena block.
  std::vector<Range> ranges;
  std::vector<double> cells;
  double* remap(double* p) {
    if (!p) return p;
    auto it = std::upper_bound(
        ranges.begin(), ranges.end(), p,
        [](const double* q, const Range& r) { return q < r.base; });
    if (it == ranges.begin()) return p;
    --it;
    if (p >= it->base && p < it->base + it->used)
      return cells.data() + it->offset + static_cast<size_t>(p - it->base);
    return p;
  }
};

template <class T>
class MappedBuffer {
 public:
  MappedBuffer() = default;
  MappedBuffer(const MappedBuffer&) = delete;
  MappedBuffer& operator=(const MappedBuffer&) = delete;
  MappedBuffer(MappedBuffer&& other) noexcept
      : data_(other.data_), capacity_(other.capacity_) {
    other.data_ = nullptr;
    other.capacity_ = 0;
  }
  MappedBuffer& operator=(MappedBuffer&& other) noexcept {
    if (this != &other) {
      release();
      data_ = other.data_;
      capacity_ = other.capacity_;
      other.data_ = nullptr;
      other.capacity_ = 0;
    }
    return *this;
  }
  ~MappedBuffer() { release(); }

  static MappedBuffer allocate(size_t n) {
    MappedBuffer buf;
    if (n == 0) return buf;
    const size_t bytes = n * sizeof(T);
#if defined(_WIN32)
    void* p =
        VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) throw std::bad_alloc();
#else
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
#endif
    buf.data_ = static_cast<T*>(p);
    buf.capacity_ = n;
    return buf;
  }

  T* data() const { return data_; }
  size_t capacity() const { return capacity_; }

 private:
  void release() {
    if (!data_) return;
#if defined(_WIN32)
    VirtualFree(data_, 0, MEM_RELEASE);
#else
    munmap(data_, capacity_ * sizeof(T));
#endif
    data_ = nullptr;
    capacity_ = 0;
  }
  T* data_ = nullptr;
  size_t capacity_ = 0;
};

template <class T>
class MappedVector {
 public:
  using value_type = T;
  size_t size() const { return size_; }
  size_t capacity() const { return buf_.capacity(); }
  T* data() { return buf_.data(); }
  const T* data() const { return buf_.data(); }
  T& operator[](size_t i) { return buf_.data()[i]; }
  const T& operator[](size_t i) const { return buf_.data()[i]; }

  void push_back(const T& v) {
    if (size_ == buf_.capacity())
      grow(std::max<size_t>(buf_.capacity() * 2, 64));
    buf_.data()[size_++] = v;
  }
  void clear() { size_ = 0; }
  void reset() {
    buf_ = MappedBuffer<T>{};
    size_ = 0;
  }
  void right_size(size_t used) {
    if (used == 0) return;
    const size_t want = used + used / 8;
    if (buf_.capacity() > 2 * want || buf_.capacity() < want)
      buf_ = MappedBuffer<T>::allocate(want);
    size_ = 0;
  }

 private:
  void grow(size_t want) {
    MappedBuffer<T> fresh = MappedBuffer<T>::allocate(want);
    if (size_) std::copy_n(buf_.data(), size_, fresh.data());
    buf_ = std::move(fresh);
  }
  MappedBuffer<T> buf_;
  size_t size_ = 0;
};

struct BlockArena {
  struct Block {
    MappedBuffer<double> data;
    size_t capacity = 0;
    size_t used = 0;
  };
  static constexpr size_t min_block = size_t{1} << 16;
  std::vector<Block> blocks;
  double* next = nullptr;
  double* limit = nullptr;
  size_t cursor = 0, closed = 0;

  static Block make(size_t capacity) {
    Block block;
    block.data = MappedBuffer<double>::allocate(capacity);
    block.capacity = capacity;
#ifndef NDEBUG
    std::fill_n(block.data.data(), capacity,
                std::numeric_limits<double>::quiet_NaN());
#endif
    return block;
  }
  double* allocate(int64_t count) {
    if (count < 0 ||
        static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max() / 2)
      throw std::length_error("structured loop storage overflow");
    const size_t n = static_cast<size_t>(count);
    if (n > static_cast<size_t>(limit - next)) grow(n);
    double* result = next;
    next += n;
    return result;
  }
  // Blocks past the cursor stay allocated: freeing them on a rewind would
  // make the next one cost a fresh block twice the size.
  __attribute__((noinline)) void grow(size_t n) {
    if (blocks.empty()) {
      blocks.push_back(make(std::max(n, min_block)));
      cursor = 0;
    } else {
      blocks[cursor].used = used_here();
      closed += blocks[cursor].used;
      if (cursor + 1 < blocks.size() && n <= blocks[cursor + 1].capacity) {
        ++cursor;
      } else {
        blocks.resize(cursor + 1);
        blocks.push_back(
            make(std::max({n, min_block, blocks[cursor].capacity * 2})));
        cursor = blocks.size() - 1;
      }
    }
    open(0);
  }
  void open(size_t at) {
    next = blocks[cursor].data.data() + at;
    limit = blocks[cursor].data.data() + blocks[cursor].capacity;
  }
  size_t used_here() const {
    return blocks.empty()
               ? 0
               : static_cast<size_t>(next - blocks[cursor].data.data());
  }
  size_t used() const { return closed + used_here(); }
  // One block sized for the evaluation just finished, so a steady-state
  // evaluation never pays block growth and never keeps the first
  // evaluation's larger recording footprint.
  void clear() {
    const size_t high = used();
    const size_t want = std::max(min_block, high + high / 8);
    if (blocks.size() != 1 || blocks[0].capacity > 2 * want ||
        blocks[0].capacity < want) {
      blocks.clear();
      blocks.push_back(make(want));
    }
    cursor = closed = 0;
    open(0);
  }
};

template <class T>
void right_size(std::vector<T>& v, size_t used) {
  if (used == 0) return;
  const size_t want = used + used / 8;
  if (v.capacity() > 2 * want || v.capacity() < want) {
    std::vector<T> fresh;
    fresh.reserve(want);
    v.swap(fresh);
  }
  v.clear();
}

template <class T>
void right_size(std::vector<T>& v) {
  right_size(v, v.size());
}

struct Version {
  double* value;
  int64_t adjoint;  // >= 0 offset; -1 inactive; <= -2 import -(adjoint + 2)
  int32_t owner = -1;
  bool constant = false;
};

struct Record {
  enum Kind : uint8_t { Kernel, InPlace, Copy };
  uint8_t kind;
  uint32_t site;
  int64_t handles;  // Kernel: first saved input version; InPlace: undo offset
  int64_t out;      // Kernel: out version; InPlace: base; Copy: from
  int64_t other;    // InPlace: rhs version; Copy: to
};
static_assert(sizeof(Record) == 32, "records are the largest tape entry");

enum FrozenCallFlag : uint8_t {
  kFrozenCallHasOut2 = 1,
  kFrozenCallActive = 2,
  kFrozenCallReusePrimal = 4,
};

struct FrozenCall {
  uint32_t site = 0;
  uint32_t ptr_offset = 0;
  uint32_t adj_offset = 0;
  uint16_t n_in = 0;
  uint8_t flags = 0;
};

struct FrozenInPlace {
  double* base = nullptr;
  const double* rhs = nullptr;
  uint32_t pos_offset = 0, pos_count = 0;
  uint32_t old_offset = 0;
  uint32_t sel_offset = 0, sel_count = 0;
  uint32_t site = 0;
  int32_t shift = 0;
};

struct FrozenCopy {
  const double* src = nullptr;
  double* dst = nullptr;
  int64_t len = 0;
  uint32_t site = 0;
};

struct FrozenSet {
  double* ptr = nullptr;
  double value = 0;
};

struct FrozenGuardIf {
  const double* a = nullptr;
  bool decision = false;
};

struct FrozenGuardFor {
  const double* a = nullptr;
  const double* b = nullptr;
  double va = 0, vb = 0;
};

struct FrozenTarget {
  const double* value = nullptr;
  int32_t adjoint = -1;
};

struct FrozenImport {
  double* dst = nullptr;
  int64_t len = 0;
  int input = 0;
  int64_t offset = 0;
  bool data_only = false;
};

// Replay checks that a data-only import still holds the value it recorded.
// It compares bits rather than values: a Stan local that is declared but not
// yet assigned holds NaN, and NaN never equals itself.
bool same_import(const double* now, const double* recorded, int64_t len) {
  return std::memcmp(now, recorded,
                     static_cast<size_t>(len) * sizeof(double)) == 0;
}

// A read whose selector is constant: the position of every output element
// is fixed for the life of the frozen stream, so replay is a plain gather
// (forward) or scatter-add (backward), with no index validation at all.
enum FrozenGatherFlag : uint8_t { kFrozenGatherActive = 1 };
struct FrozenGather {
  const double* src = nullptr;
  double* dst = nullptr;
  uint32_t pos_offset = 0, pos_count = 0;
  uint32_t adj_offset = 0;
  uint8_t flags = 0;
  uint32_t site = 0;
  int32_t shift = 0;
};

struct StreamInstr {
  enum Kind : uint8_t {
    Call,
    InPlace,
    Copy,
    GuardIf,
    GuardFor,
    Tgt,
    Set,
    Gather,
    AdjointCall,
    // Only in a stream after build_stream_micros: index names a MicroSpan of
    // fwd_runs (in program) or bwd_runs (in backward_order).
    FwdRun,
    BwdRun
  } kind;
  uint32_t index = 0;
};

struct MicroSpan {
  uint32_t begin = 0, end = 0;
};

struct Stream {
  std::vector<StreamInstr> program;
  std::vector<StreamInstr> backward_order;
  std::vector<FrozenCall> calls;
  std::vector<FrozenInPlace> inplaces;
  std::vector<FrozenCopy> copies;
  std::vector<FrozenGuardIf> guards_if;
  std::vector<FrozenGuardFor> guards_for;
  std::vector<FrozenTarget> targets;
  std::vector<int64_t> target_adj_version;
  std::vector<FrozenSet> sets;
  std::vector<FrozenGather> gathers;

  std::vector<double*> call_ptrs;
  std::vector<double*> call_adj;
  std::vector<int64_t> call_adj_version;
  std::vector<int32_t> inplace_pos;
  std::vector<const double*> inplace_sel_ptr;
  std::vector<double> inplace_sel_snapshot;
  std::vector<double*> inplace_adj;
  std::vector<int64_t> inplace_adj_version;
  std::vector<double*> copy_adj;
  std::vector<int64_t> copy_adj_version;
  std::vector<int64_t> gather_pos;
  std::vector<double*> gather_adj;
  std::vector<int64_t> gather_adj_version;

  std::vector<int64_t> inplace_base_len;
  std::vector<int64_t> gather_src_len;

  ArenaSnapshot arena;
  std::vector<double> adjoints;
  std::vector<double> inplace_old;
  std::vector<double> target_work;

  std::vector<FrozenImport> imports;
  std::vector<const double*> output_value;
  std::vector<int64_t> output_len;
  std::vector<int32_t> output_adjoint;
  int64_t adjoint_size = 0;

  // Scalar kernel calls that replay as micro-ops (build_stream_micros). The
  // logical counts are the instruction and backward counts before the build.
  std::vector<FwdMicro> fwd_micro;
  std::vector<BwdMicro> bwd_micro;
  std::vector<MicroSpan> fwd_runs, bwd_runs;
  size_t logical_instructions = 0, logical_backward = 0;
  bool micro_built = false;

  size_t instruction_count() const {
    return micro_built ? logical_instructions : program.size();
  }
  size_t backward_count() const {
    return micro_built ? logical_backward : backward_order.size();
  }

  // A sealed frame owns all saved values and code. These vectors only stage
  // the next frame, so clear their contents while retaining recording capacity.
  // finish_frames destroys this Stream; replay retains none of this storage.
  void clear_frame_recording() {
    program.clear();
    backward_order.clear();
    calls.clear();
    inplaces.clear();
    copies.clear();
    guards_if.clear();
    guards_for.clear();
    targets.clear();
    target_adj_version.clear();
    sets.clear();
    gathers.clear();
    call_ptrs.clear();
    call_adj.clear();
    call_adj_version.clear();
    inplace_pos.clear();
    inplace_sel_ptr.clear();
    inplace_sel_snapshot.clear();
    inplace_adj.clear();
    inplace_adj_version.clear();
    copy_adj.clear();
    copy_adj_version.clear();
    gather_pos.clear();
    gather_adj.clear();
    gather_adj_version.clear();
    inplace_base_len.clear();
    gather_src_len.clear();
    adjoints.clear();
    inplace_old.clear();
    target_work.clear();
    imports.clear();
    output_value.clear();
    output_len.clear();
    output_adjoint.clear();
    arena.ranges.clear();
    arena.cells.clear();
    adjoint_size = 0;
    fwd_micro.clear();
    bwd_micro.clear();
    fwd_runs.clear();
    bwd_runs.clear();
    logical_instructions = logical_backward = 0;
    micro_built = false;
  }
};

// The frame path seals a bounded recording at each outer trip. Large loops
// select it automatically (prefer_frames); STANLI_STRUCTURED_FRAMES=1 forces
// it. Code contains relative operands; frame bindings carry the execution's
// external addresses and derivative identities.
struct FrameCode {
  std::vector<uint64_t> words;
  std::vector<uint32_t> backward;
  std::vector<int64_t> positions;
};
struct FrameAdjoint {
  int64_t id = -1, shift = 0, promotion = -1;
  bool operator==(const FrameAdjoint& b) const {
    return id == b.id && shift == b.shift && promotion == b.promotion;
  }
};
struct LoopFrame {
  std::shared_ptr<const FrameCode> code;
  std::vector<double> values, old, literals;
  std::vector<double*> bindings;
  std::vector<FrameAdjoint> adj_bindings;
  int64_t adjoint_base = 0;
};
// Reused only while building the frame tape. Every field is overwritten or
// cleared before the next seal, and this scratch is released before replay.
struct FrameSealScratch {
  struct Layout {
    std::shared_ptr<const FrameCode> code;
    size_t instructions;
  };
  std::vector<int64_t> live_ids, remap, lengths;
  std::vector<std::pair<const double*, int64_t>> ranges;
  ArenaSnapshot snapshot;
  std::vector<Version> versions;
  std::vector<Layout> layouts;
};
struct FrameTape {
  std::unique_ptr<FrameSealScratch> sealing;
  std::vector<std::unique_ptr<LoopFrame>> frames;
  std::unordered_map<size_t, std::vector<std::shared_ptr<const FrameCode>>>
      codes;
  std::vector<FrozenImport> imports;
  std::vector<const double*> outputs, targets;
  std::vector<FrameAdjoint> output_adjoints, target_adjoints;
  std::vector<double> adjoints, target_work;
  std::vector<int64_t> promotions;
  std::unordered_map<int64_t, int64_t> promotion_links;
  int64_t adjoint_base = 0;
  size_t version_peak = 0, recording_cells = 0;
  size_t layout_attempts = 0, layout_matches = 0;
  // Offsets in the first frame of the initial slot values. Their versions are
  // never owned, so no in-place write changes them during an evaluation.
  std::vector<std::pair<int64_t, int64_t>> initial;
  bool ready = false;
};

double* resolve_adjoint(int64_t id, double* adjoints, const StructuredLoop& p,
                        KernelCtx& outer) {
  if (id >= 0) return adjoints + id;
  if (id == -1) return nullptr;
  const auto& in = p.imports[static_cast<size_t>(-(id + 2))];
  double* base = outer.in_adj[in.input].data;
  return base ? base + in.offset : nullptr;
}

double* pack_import_adjoint(int64_t id) {
  return reinterpret_cast<double*>((static_cast<uintptr_t>(-(id + 2)) << 1) |
                                   uintptr_t{1});
}

double* resolve_pooled_adjoint(double* slot, const StructuredLoop& p,
                               KernelCtx& outer) {
  const auto bits = reinterpret_cast<uintptr_t>(slot);
  if (!(bits & uintptr_t{1})) return slot;
  const auto& in = p.imports[static_cast<size_t>(bits >> 1)];
  double* base = outer.in_adj[in.input].data;
  return base ? base + in.offset : nullptr;
}

double reduce_target(std::vector<double>& work, bool compensated) {
  if (compensated && static_cast<int64_t>(work.size()) > kPlainSumMax)
    return compensated_sum(work.data(), static_cast<int64_t>(work.size()));
  // Stan's var accumulator reduces a prefix into the first element of its
  // next buffer. Its scalar value expression therefore sums in source order.
  double sum = 0.0;
  for (double value : work) sum += value;
  return sum;
}

// A varying container seed cannot be folded across draws. If a published
// carry is initialized from that seed and only updated in place, bounding its
// storage can avoid retaining a separate full-container recording per loop.
// Immutable/data-seeded loops retain their existing forward replay benefit.
bool has_varying_output_carry(const StructuredLoop& p) {
  std::vector<uint8_t> seeded(p.body.slots.size(), 0);
  for (const auto& in : p.imports)
    seeded[in.slot] = !in.data_only && length(p, in.slot) > 1;
  bool scanning = true, found = false;
  const auto prefix = [&](const auto& self, const Node& n) -> void {
    if (!scanning) return;
    switch (n.kind) {
      case Node::Sequence:
        for (const auto& child : n.children) self(self, child);
        return;
      case Node::Alias:
        seeded[n.dst] = seeded[n.src];
        return;
      case Node::KernelCall: {
        const Op& op = p.body.ops[n.op];
        seeded[op.out] = 0;
        if (op.out2 >= 0) seeded[op.out2] = 0;
        if (n.storage == Node::InPlace) seeded[op.in[0]] = 0;
        return;
      }
      case Node::For:
      case Node::While: {
        std::vector<uint8_t> updated(seeded.size(), 0),
            overwritten(seeded.size(), 0);
        const auto body = [&](const auto& visit, const Node& child) -> void {
          if (child.kind == Node::KernelCall) {
            const Op& op = p.body.ops[child.op];
            if (child.storage == Node::InPlace) {
              updated[op.in[0]] = 1;
            } else {
              overwritten[op.out] = 1;
              if (op.out2 >= 0) overwritten[op.out2] = 1;
            }
          } else if (child.kind == Node::Alias) {
            overwritten[child.dst] = 1;
          } else if (child.kind == Node::For) {
            overwritten[child.iterator] = 1;
          }
          for (const auto& nested : child.children) visit(visit, nested);
        };
        body(body, n);
        for (int out : p.outputs)
          found |= seeded[out] && updated[out] && !overwritten[out];
        scanning = false;
        return;
      }
      case Node::Target:
        return;
      default:
        // Do not infer a unique initialization through conditional control.
        scanning = false;
        return;
    }
  };
  prefix(prefix, p.root);
  return found;
}

struct LoopState : KernelState {
  const StructuredLoop& p;
  BlockArena arena;
  std::vector<double> workspace;
  MappedVector<Version> versions;
  // Recording-only provenance, conditional on the stream's guards, for
  // containers with constant and varying cells. Keys are versions, so
  // copy-on-write aliases keep their own facts.
  std::unordered_map<int64_t, std::vector<uint8_t>> constant_cells;
  std::vector<int64_t> bindings;
  std::vector<int64_t> handles;
  std::vector<double> undo;
  std::vector<Record> records;
  std::vector<int64_t> target_refs;
  std::vector<int64_t> node_generation, node_version, node_version2;
  std::vector<int64_t> loop_generation, loop_version;
  std::vector<KernelCtx> ctx;
  std::vector<const Node*> sites;
  std::vector<uint32_t> transient_sites;
  std::vector<const Node*> transient_loops;
  std::vector<double> adjoints;
  std::vector<double> target_work;
  size_t version_peak = 0;
  size_t record_arena = 0, record_versions = 0;
  uint64_t effects = 0;
  size_t visits = 0, reused_primal_cells = 0;
  int64_t adjoint_size = 0;
  bool reverse_ready = false;
  bool frame_clone_ready = false;
  bool memo_ready = false;
  bool has_reusable_primals = false;
  bool reuse_primals = false;
  bool bounded_forward_eligible = true;
  bool varying_output_carry = false;
  bool diagnostics = debug_env("STANLI_STRUCTURED_LOOP_DIAGNOSTICS") != nullptr;
  bool report_tape = diagnostics;
  bool no_replay = debug_env("STANLI_NO_STRUCTURED_REPLAY") != nullptr;
  bool stream_micros = debug_env("STANLI_NO_STRUCTURED_MICRO") == nullptr;
  bool cell_constants =
      debug_env("STANLI_NO_STRUCTURED_CELL_CONSTANTS") == nullptr;
  std::unique_ptr<Stream> stream;
  std::unique_ptr<Stream> building;
  std::unique_ptr<FrameTape> frames;
  bool frame_mode = false;
  bool frame_auto = false;
  bool frame_instance =
      debug_env("STANLI_NO_STRUCTURED_FRAME_INSTANCE") == nullptr;
  const double* initial = nullptr;
  bool check_frame_instance =
      debug_env("STANLI_STRUCTURED_CHECK_FRAME_INSTANCE") != nullptr;
  std::vector<uint8_t> observable;
  bool last_replayed = false;
  size_t respecialized = 0;

  bool clone_from(const KernelState& source) override;

  explicit LoopState(const StructuredLoop& plan)
      : p(plan),
        workspace(static_cast<size_t>(plan.workspace_size), 0.0),
        node_generation(plan.site_count, -1),
        node_version(plan.site_count, -1),
        node_version2(plan.site_count, -1),
        loop_generation(plan.loop_count, 0),
        loop_version(plan.loop_count, -1),
        ctx(plan.site_count),
        sites(plan.site_count, nullptr),
        observable(plan.site_count, 0) {
    // Replay would skip a draw it recorded as constant, and a guard that
    // fails partway re-records after some draws have already been taken.
    no_replay |= !plan.cache_execution_path ||
                 std::any_of(plan.body.ops.begin(), plan.body.ops.end(),
                             [](const Op& op) { return op.opcode == OP_RNG; });
    const char* frame_option = debug_env("STANLI_STRUCTURED_FRAMES");
    frame_mode = !no_replay && plan.outer_loop_index >= 0 && frame_option &&
                 frame_option[0] == '1';
    frame_auto = !no_replay && plan.outer_loop_index >= 0 && !frame_option;
    collect(plan.root);
    if (!no_replay && bounded_forward_eligible)
      varying_output_carry = has_varying_output_carry(plan);
    for (size_t site = 0; site < sites.size(); ++site) {
      const Node* n = sites[site];
      if (!n) throw std::logic_error("structured loop site numbering is stale");
      const Op& op = p.body.ops[n->op];
      has_reusable_primals |= n->reuse_primal_output;
      observable[site] = op.opcode == OP_PRINT || op.opcode == OP_RNG;
      KernelCtx& c = ctx[site];
      c.n_in = op.n_in;
      c.variant = op.variant;
      c.idata = op.idata;
      c.n_idata = op.n_idata;
      c.udata = op.udata;
      c.dyn_capacity = op.dyn_capacity;
      c.dyn_extent_in = op.dyn_extent_in;
      c.dyn_lengths = op.dyn_lengths;
      for (int k = 0; k < op.n_in; ++k) {
        const int64_t len = p.body.slots[op.in[k]].len;
        c.in[k] = Desc{nullptr, len};
        c.in_adj[k] = Desc{nullptr, len};
      }
      c.out = Desc{nullptr, p.body.slots[op.out].len};
      c.out_adj_vec = Desc{nullptr, p.body.slots[op.out].len};
      if (op.out2 >= 0) c.out2 = Desc{nullptr, p.body.slots[op.out2].len};
      if (n->storage == Node::Transient)
        transient_sites.push_back(static_cast<uint32_t>(site));
    }
  }

  void collect(const Node& n, unsigned loop_depth = 0) {
    if (n.kind == Node::KernelCall) {
      if (n.site >= sites.size())
        throw std::logic_error("structured loop site numbering is stale");
      sites[n.site] = &n;
      const Op& op = p.body.ops[n.op];
      // Retained replay keeps container invariants by pointer and can fold
      // them across evaluations. Dense snapshots would copy them per trip.
      if (n.invariant_loop >= 0 &&
          (length(p, op.out) > 1 || length(p, op.out2) > 1))
        bounded_forward_eligible = false;
    }
    // A repeated container assignment is a cheap version binding in the
    // retained path; copying it per trip can outweigh removing the tape.
    if (n.kind == Node::Alias && loop_depth > 0 && length(p, n.dst) > 1)
      bounded_forward_eligible = false;
    if (n.kind == Node::For && n.storage == Node::Transient)
      transient_loops.push_back(&n);
    const bool loop = n.kind == Node::For || n.kind == Node::While;
    for (const auto& c : n.children) collect(c, loop_depth + loop);
  }

  void release() {
    constant_cells.clear();
    arena.clear();
    version_peak = std::max(version_peak, versions.size());
    versions.right_size(version_peak);
    version_peak = 0;
    right_size(handles);
    right_size(undo);
    right_size(records);
    right_size(target_refs);
    adjoint_size = 0;
    reverse_ready = false;
  }
};

void seal_frame(LoopState& s);

constexpr int64_t kReservePrefixTrips = 8;

// Only a recording that would grow a large working version table selects the
// frame path automatically. Use the already executed prefix, not a new prep
// pass or a body/model fingerprint. The threshold bounds the metadata we are
// willing to grow; numerical history is accounted separately.
bool prefer_frames(const LoopState& s, int64_t trips, int64_t sampled) {
  constexpr double max_version_bytes = 128.0 * 1024 * 1024;
  constexpr size_t min_instructions_per_trip = 128;
  constexpr size_t version_bytes = sizeof(Version);
  return s.frame_auto &&
         static_cast<double>(s.versions.size()) * version_bytes *
                 (static_cast<double>(trips) / sampled) >
             max_version_bytes &&
         s.building->program.size() / static_cast<size_t>(sampled) >=
             min_instructions_per_trip;
}

struct RecordingPoolSizes {
  size_t program = 0, gather_pos = 0, gather_adj_version = 0, gathers = 0,
         call_ptrs = 0, call_adj_version = 0, calls = 0, copy_adj_version = 0,
         copies = 0, inplace_pos = 0, inplace_old = 0, inplace_sel_ptr = 0,
         inplace_sel_snapshot = 0, inplace_adj_version = 0, inplaces = 0,
         guards_if = 0, guards_for = 0, sets = 0, targets = 0,
         target_adj_version = 0;
};

RecordingPoolSizes recording_pool_sizes(const Stream& st) {
  return RecordingPoolSizes{st.program.size(),
                            st.gather_pos.size(),
                            st.gather_adj_version.size(),
                            st.gathers.size(),
                            st.call_ptrs.size(),
                            st.call_adj_version.size(),
                            st.calls.size(),
                            st.copy_adj_version.size(),
                            st.copies.size(),
                            st.inplace_pos.size(),
                            st.inplace_old.size(),
                            st.inplace_sel_ptr.size(),
                            st.inplace_sel_snapshot.size(),
                            st.inplace_adj_version.size(),
                            st.inplaces.size(),
                            st.guards_if.size(),
                            st.guards_for.size(),
                            st.sets.size(),
                            st.targets.size(),
                            st.target_adj_version.size()};
}

template <class T>
void shrink_if_loose(std::vector<T>& v) {
  if (v.capacity() > v.size() + v.size() / 16) v.shrink_to_fit();
}

template <class T>
void reserve_for_remaining(std::vector<T>& v, size_t before, size_t after,
                           int64_t prefix_trips, int64_t remaining_trips) {
  if (after <= before || remaining_trips <= 0 || prefix_trips <= 0) return;
  const int64_t grown = static_cast<int64_t>(after - before);
  const int64_t projected = mul(grown, remaining_trips) / prefix_trips;
  const size_t want = add(static_cast<int64_t>(after), projected);
  if (v.capacity() < want) v.reserve(want);
}

void reserve_remaining_trips(Stream& st, const RecordingPoolSizes& before,
                             const RecordingPoolSizes& after,
                             int64_t prefix_trips, int64_t remaining_trips) {
  reserve_for_remaining(st.program, before.program, after.program, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.gather_pos, before.gather_pos, after.gather_pos,
                        prefix_trips, remaining_trips);
  reserve_for_remaining(st.gather_adj_version, before.gather_adj_version,
                        after.gather_adj_version, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.gathers, before.gathers, after.gathers, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.call_ptrs, before.call_ptrs, after.call_ptrs,
                        prefix_trips, remaining_trips);
  reserve_for_remaining(st.call_adj_version, before.call_adj_version,
                        after.call_adj_version, prefix_trips, remaining_trips);
  reserve_for_remaining(st.calls, before.calls, after.calls, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.copy_adj_version, before.copy_adj_version,
                        after.copy_adj_version, prefix_trips, remaining_trips);
  reserve_for_remaining(st.copies, before.copies, after.copies, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.inplace_pos, before.inplace_pos, after.inplace_pos,
                        prefix_trips, remaining_trips);
  reserve_for_remaining(st.inplace_old, before.inplace_old, after.inplace_old,
                        prefix_trips, remaining_trips);
  reserve_for_remaining(st.inplace_sel_ptr, before.inplace_sel_ptr,
                        after.inplace_sel_ptr, prefix_trips, remaining_trips);
  reserve_for_remaining(st.inplace_sel_snapshot, before.inplace_sel_snapshot,
                        after.inplace_sel_snapshot, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.inplace_adj_version, before.inplace_adj_version,
                        after.inplace_adj_version, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.inplaces, before.inplaces, after.inplaces,
                        prefix_trips, remaining_trips);
  reserve_for_remaining(st.guards_if, before.guards_if, after.guards_if,
                        prefix_trips, remaining_trips);
  reserve_for_remaining(st.guards_for, before.guards_for, after.guards_for,
                        prefix_trips, remaining_trips);
  reserve_for_remaining(st.sets, before.sets, after.sets, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.targets, before.targets, after.targets, prefix_trips,
                        remaining_trips);
  reserve_for_remaining(st.target_adj_version, before.target_adj_version,
                        after.target_adj_version, prefix_trips,
                        remaining_trips);
}

#include "structured_recording.inc"
#include "structured_memo.inc"
#include "structured_instance.inc"

struct Relocation;
struct RecorderSnapshot;

struct Execution {
  const StructuredLoop& p;
  LoopState& s;
  KernelCtx& outer;
  enum Flow { Normal, Break, Continue };
  std::unique_ptr<RecordingProgram> recording[2];
  int recording_enabled = -1;
  bool instancing = false, observed = false;
  std::unique_ptr<FrameInstances> instances;
  TripCapture* capture = nullptr;
  Flow recording_forward(const Node& root, size_t which);
  bool compiled_recording();
  void observe();
  FrameLoc locate(const double* ptr);
  void image_state(StateImage& out, int64_t local);
  std::vector<uint8_t> generations() const;
  void begin_trip();
  void end_trip(Flow flow);
  void end_loop();
  FrameInstances::Context context(size_t back) const;
  bool predicted_current() const;
  void note_frame();
  void adopt(Flow flow, size_t instructions);
  template <class F>
  void plan_operands(const PlanOp& op, F&& f) const;
  void plan_accesses(FrameTemplate& t) const;
  void plan_schedule(FrameTemplate& t) const;
  bool admit(const FrameTemplate& t, Relocation& r);
  double* place(const Relocation& r, const FrameLoc& at, LoopFrame& local,
                bool& ok) const;
  bool run_plan(FrameTemplate& t, const Relocation& r, LoopFrame& frame,
                double outer_value);
  bool shift_bindings(const FrameTemplate& t, LoopFrame& frame);
  void commit(const FrameTemplate& t, const Relocation& r,
              std::unique_ptr<LoopFrame> frame);
  bool instance_trip(double outer_value, Flow& flow,
                     const std::function<Flow()>& record);
  void snapshot(RecorderSnapshot& out) const;
  void restore(const RecorderSnapshot& from);
  void check_instance(const RecorderSnapshot& before,
                      const std::function<Flow()>& record, Flow flow);
  void forward_instance(const FrameTemplate& t, LoopFrame& frame);
  static constexpr size_t no_memo = std::numeric_limits<size_t>::max();
  template <bool Trace>
  size_t dispatch(RecordingProgram& program, size_t pc, size_t stop,
                  DataLoopTrace* trace);
  size_t memo_enter(RecordingProgram& program, size_t pc);
  template <class Operand>
  bool memo_key(RecordingProgram& program, const DataLoopCandidate& candidate,
                Operand&& operand);
  const DataLoopMemo* memo_select(RecordingProgram& program, size_t pc,
                                  bool keyed, bool& trace, uint64_t& hash);
  void memo_replay(RecordingProgram& program, const DataLoopMemo& memo);
  void run_step(RecordingProgram& program, size_t pc);
  void trace_inputs(RecordingProgram& program, DataLoopTrace& trace,
                    const Op& op);
  void trace_condition(RecordingProgram& program, DataLoopTrace& trace,
                       int slot);
  void trace_stepped(RecordingProgram& program, DataLoopTrace& trace, int slot);
  void trace_event(DataLoopTrace& trace, const DataLoopMemo::Event& event);
  void trace_bump(DataLoopTrace& trace, int loop);
  void trace_cells(RecordingProgram& program, DataLoopTrace& trace,
                   const Node& n, int slot);
  void trace_bound(RecordingProgram& program, DataLoopTrace& trace, int slot);
  void trace_unbound(RecordingProgram& program, int slot);
  void trace_capture(RecordingProgram& program, DataLoopTrace& trace, int slot,
                     int64_t length);
  void trace_kernel(RecordingProgram& program, DataLoopTrace& trace, size_t pc);
  void trace_alias(RecordingProgram& program, DataLoopTrace& trace, size_t pc);
  void trace_target(RecordingProgram& program, DataLoopTrace& trace, size_t pc);

  double* value(int slot) const {
    return s.versions[static_cast<size_t>(s.bindings[slot])].value;
  }
  double* adj(int64_t version) const {
    const int64_t a = s.versions[static_cast<size_t>(version)].adjoint;
    if (a >= 0) return s.adjoints.data() + a;
    if (a == -1) return nullptr;
    const auto& in = p.imports[static_cast<size_t>(-(a + 2))];
    double* base = outer.in_adj[in.input].data;
    return base ? base + in.offset : nullptr;
  }
  bool active(int64_t version) const {
    const int64_t a = s.versions[static_cast<size_t>(version)].adjoint;
    if (a >= 0) return true;
    if (a == -1) return false;
    return outer.in_adj[p.imports[static_cast<size_t>(-(a + 2))].input].data !=
           nullptr;
  }
  int64_t make_version(double* value, int64_t adjoint, bool constant = false) {
    s.versions.push_back(Version{value, adjoint, -1, constant});
    return static_cast<int64_t>(s.versions.size()) - 1;
  }
  bool in_workspace(const double* ptr) const {
    return ptr >= s.workspace.data() &&
           ptr < s.workspace.data() + s.workspace.size();
  }
  bool is_const(int64_t version) const {
    return s.versions[static_cast<size_t>(version)].constant != 0;
  }
  bool inputs_const(const Op& op) const {
    for (int k = 0; k < op.n_in; ++k)
      if (!is_const(s.bindings[op.in[k]])) return false;
    return true;
  }
  bool selected_cells_const(const Node& n, const Op& op,
                            const KernelCtx& c) const {
    if (!s.building || !s.cell_constants || !gather_eligible(n, op))
      return false;
    // The normal index kernel has already validated/evaluated this read.
    // Only constant selectors can fold it; varying selectors still replay.
    const int64_t base = s.bindings[op.in[0]];
    const auto it = s.constant_cells.find(base);
    if (it == s.constant_cells.end()) return false;
    const bool constant = selected_cells_constant(
        it->second, *static_cast<const DynamicIndexSpec*>(op.udata), c);
    if (capture) capture->cells(n, op, c, base, constant);
    return constant;
  }
  int64_t hold(int64_t version) {
    Version& entry = s.versions[static_cast<size_t>(version)];
    if (entry.constant) entry.owner = -1;
    return version;
  }
  double* materialize(int64_t version, int64_t len) {
    double* v = s.versions[static_cast<size_t>(version)].value;
    if (!is_const(version)) return v;
    if (!in_workspace(v)) {
      hold(version);
      return v;
    }
    double* copy = s.arena.allocate(len);
    std::copy_n(v, len, copy);
    if (capture) capture->copy(v, copy, len);
    return copy;
  }

  int64_t reserve_adjoint(int64_t len) {
    const int64_t at = s.adjoint_size;
    s.adjoint_size = add(s.adjoint_size, len);
    return at;
  }

  void bind_inputs(const Op& op, KernelCtx& c) const {
    for (int k = 0; k < op.n_in; ++k) c.in[k].data = value(op.in[k]);
    if (c.dyn_lengths) apply_dynamic_length(c);
  }

  // A logged index read whose selector cells are all constant always picks
  // the same positions; log_call diverts those into a plain gather instead.
  bool gather_eligible(const Node& n, const Op& op) const {
    if (!replays_as_gather(n, op)) return false;
    for (int k = 1; k < op.n_in; ++k)
      if (!is_const(s.bindings[op.in[k]])) return false;
    return true;
  }

  void log_gather(const Node& n, const Op& op, const KernelCtx& c) {
    Stream& st = *s.building;
    const auto& spec = *static_cast<const DynamicIndexSpec*>(op.udata);
    const uint32_t pos_offset = static_cast<uint32_t>(st.gather_pos.size());
    index_positions(spec, c, false,
                    [&](int64_t, int64_t at) { st.gather_pos.push_back(at); });
    const uint32_t pos_count =
        static_cast<uint32_t>(st.gather_pos.size()) - pos_offset;
    if (capture)
      capture->gather(n, op, c, st.gather_pos.data() + pos_offset, pos_count);
    double* src = materialize(s.bindings[op.in[0]], p.body.slots[op.in[0]].len);
    uint32_t adj_offset = 0;
    uint8_t flags = 0;
    if (n.active) {
      flags |= kFrozenGatherActive;
      adj_offset = static_cast<uint32_t>(st.gather_adj_version.size());
      st.gather_adj_version.push_back(s.bindings[op.in[0]]);
      st.gather_adj_version.push_back(s.bindings[op.out]);
    }
    const uint32_t idx = static_cast<uint32_t>(st.gathers.size());
    st.program.push_back(StreamInstr{StreamInstr::Gather, idx});
    st.gather_src_len.push_back(p.body.slots[op.in[0]].len);
    st.gathers.push_back(FrozenGather{src, c.out.data, pos_offset, pos_count,
                                      adj_offset, flags, n.site});
  }

  void log_call(const Node& n, const Op& op, const KernelCtx& c,
                bool cached_primal = false) {
    if (!s.building) return;
    if (!cached_primal && gather_eligible(n, op)) {
      log_gather(n, op, c);
      return;
    }
    Stream& st = *s.building;
    const uint32_t ptr_offset = static_cast<uint32_t>(st.call_ptrs.size());
    for (int k = 0; k < op.n_in; ++k)
      st.call_ptrs.push_back(
          materialize(s.bindings[op.in[k]], p.body.slots[op.in[k]].len));
    st.call_ptrs.push_back(c.out.data);
    if (op.out2 >= 0) st.call_ptrs.push_back(c.out2.data);
    st.call_ptrs.push_back(c.scratch);
    uint32_t adj_offset = 0;
    if (n.active) {
      adj_offset = static_cast<uint32_t>(st.call_adj_version.size());
      for (int k = 0; k < op.n_in; ++k)
        st.call_adj_version.push_back(s.bindings[op.in[k]]);
      st.call_adj_version.push_back(s.bindings[op.out]);
      if (op.out2 >= 0) st.call_adj_version.push_back(s.bindings[op.out2]);
    }
    uint8_t flags = 0;
    if (op.out2 >= 0) flags |= kFrozenCallHasOut2;
    if (n.active) flags |= kFrozenCallActive;
    if (n.reuse_primal_output && s.reuse_primals)
      flags |= kFrozenCallReusePrimal;
    const uint32_t idx = static_cast<uint32_t>(st.calls.size());
    st.program.push_back(StreamInstr{
        cached_primal ? StreamInstr::AdjointCall : StreamInstr::Call, idx});
    st.calls.push_back(FrozenCall{n.site, ptr_offset, adj_offset,
                                  static_cast<uint16_t>(op.n_in), flags});
  }

  void run_transient(const Node& n, const Op& op, KernelCtx& c) {
    double* w = s.workspace.data() + n.workspace;
    c.out.data = w;
    w += p.body.slots[op.out].len;
    if (op.out2 >= 0) {
      c.out2.data = w;
      w += c.out2.len;
    }
    c.scratch = w;
    bind_inputs(op, c);
    n.forward(c);
    const bool folded = inputs_const(op) || selected_cells_const(n, op, c);
    if (folded && capture) capture->kernel(n, op, c);
    s.bindings[op.out] = s.node_version[n.site];
    s.versions[static_cast<size_t>(s.node_version[n.site])].constant = folded;
    if (op.out2 >= 0) {
      s.bindings[op.out2] = s.node_version2[n.site];
      s.versions[static_cast<size_t>(s.node_version2[n.site])].constant =
          folded;
    }
    if (!folded) log_call(n, op, c);
  }

  void run_retained(const Node& n, const Op& op, KernelCtx& c) {
    int64_t handles = -1;
    if (n.active && !s.building) {
      handles = static_cast<int64_t>(s.handles.size());
      for (int k = 0; k < op.n_in; ++k)
        s.handles.push_back(hold(s.bindings[op.in[k]]));
    }
    const int64_t out_len = p.body.slots[op.out].len,
                  out2_len = op.out2 >= 0 ? c.out2.len : 0;
    const bool reuse_primal = n.reuse_primal_output && s.reuse_primals;
    if (reuse_primal && s.report_tape)
      s.reused_primal_cells += static_cast<size_t>(out_len);
    double* block =
        reuse_primal
            ? s.workspace.data() + n.workspace
            : s.arena.allocate(add(add(out_len, out2_len), n.kernel_scratch));
    c.out.data = block;
    if (op.out2 >= 0) c.out2.data = block + out_len;
    c.scratch = n.kernel_scratch ? block + out_len + out2_len : nullptr;
    bind_inputs(op, c);
    n.forward(c);
    const bool folded = inputs_const(op) || selected_cells_const(n, op, c);
    if (folded && capture) capture->kernel(n, op, c);
    const int64_t out =
        make_version(block, n.active ? reserve_adjoint(out_len) : -1, folded);
    s.bindings[op.out] = out;
    int64_t out2 = -1;
    if (op.out2 >= 0) {
      out2 = make_version(block + out_len,
                          n.active ? reserve_adjoint(out2_len) : -1, folded);
      s.bindings[op.out2] = out2;
    }
    if (n.active && !s.building)
      s.records.push_back(Record{Record::Kernel, n.site, handles, out, -1});
    if (!folded) log_call(n, op, c);
  }

  void reuse_invariant_primal(const Node& n, const Op& op, KernelCtx& c) {
    const int64_t cached = s.node_version[n.site];
    c.out.data = s.versions[static_cast<size_t>(cached)].value;
    c.scratch = nullptr;
    int64_t handles = -1;
    if (!s.building) {
      handles = static_cast<int64_t>(s.handles.size());
      for (int k = 0; k < op.n_in; ++k)
        s.handles.push_back(hold(s.bindings[op.in[k]]));
    }
    const bool folded = is_const(cached);
    const int64_t out = make_version(
        c.out.data, reserve_adjoint(p.body.slots[op.out].len), folded);
    s.bindings[op.out] = out;
    if (!s.building)
      s.records.push_back(Record{Record::Kernel, n.site, handles, out, -1});
    if (!folded) log_call(n, op, c, true);
  }

  void run_in_place(const Node& n, const Op& op, KernelCtx& c) {
    const int base_slot = op.in[0];
    const auto& spec = *static_cast<const DynamicIndexSpec*>(op.udata);
    const IndexInputLayout layout = require_index_input_layout(spec, true);
    const int64_t len = p.body.slots[base_slot].len;
    const int64_t rhs = s.bindings[op.in[layout.rhs]];
    const bool rhs_active = active(rhs);
    int64_t base = s.bindings[base_slot];
    bool selectors_const = true;
    for (int k = 1; k < layout.rhs; ++k)
      selectors_const = selectors_const && is_const(s.bindings[op.in[k]]);
    const bool write_const = is_const(base) && is_const(rhs) && selectors_const;
    const bool owned_for_this_write =
        s.versions[static_cast<size_t>(base)].owner == base_slot &&
        is_const(base) == write_const;
    if (!owned_for_this_write) {
      double* copy = s.arena.allocate(len);
      std::copy_n(s.versions[static_cast<size_t>(base)].value, len, copy);
      if (capture)
        capture->copy(s.versions[static_cast<size_t>(base)].value, copy, len);
      const bool needs_adjoint = !write_const && (rhs_active || active(base));
      const int64_t fresh = make_version(
          copy, needs_adjoint ? reserve_adjoint(len) : -1, write_const);
      if (s.building && s.cell_constants && !write_const) {
        if (is_const(base)) {
          s.constant_cells.emplace(fresh, std::vector<uint8_t>(len, 1));
          if (capture) capture->flags(PlanOp::FlagsOnes, fresh, len);
        } else if (auto it = s.constant_cells.find(base);
                   it != s.constant_cells.end()) {
          s.constant_cells.emplace(fresh, it->second);
          if (capture) capture->flags(PlanOp::FlagsCopy, fresh, base);
        }
      }
      s.versions[static_cast<size_t>(fresh)].owner = base_slot;
      if (!write_const) {
        s.records.push_back(Record{Record::Copy, n.site, 0, base, fresh});
        if (s.building) {
          Stream& st = *s.building;
          st.copy_adj_version.push_back(base);
          st.copy_adj_version.push_back(fresh);
          const uint32_t idx = static_cast<uint32_t>(st.copies.size());
          st.program.push_back(StreamInstr{StreamInstr::Copy, idx});
          st.copies.push_back(
              FrozenCopy{materialize(base, len), copy, len, n.site});
        }
      }
      s.bindings[base_slot] = base = fresh;
    } else if (!write_const && rhs_active &&
               s.versions[static_cast<size_t>(base)].adjoint == -1) {
      s.versions[static_cast<size_t>(base)].adjoint = reserve_adjoint(len);
      if (s.frames) {
        auto it = s.frames->promotion_links.find(base);
        if (it != s.frames->promotion_links.end()) {
          s.frames->promotions[it->second] =
              s.versions[static_cast<size_t>(base)].adjoint;
          if (capture)
            capture->promotion(it->second,
                               s.versions[static_cast<size_t>(base)].adjoint);
        }
      }
    }
    bind_inputs(op, c);
    double* values = s.versions[static_cast<size_t>(base)].value;
    c.out.data = values;
    const double* source = c.in[layout.rhs].data;
    std::vector<uint8_t>* cells = nullptr;
    const std::vector<uint8_t>* rhs_cells = nullptr;
    const bool rhs_constant = is_const(rhs);
    if (s.building && s.cell_constants && !write_const) {
      if (auto it = s.constant_cells.find(rhs); it != s.constant_cells.end())
        rhs_cells = &it->second;
      auto it = s.constant_cells.find(base);
      if (it == s.constant_cells.end() && (rhs_constant || rhs_cells)) {
        it = s.constant_cells.emplace(base, std::vector<uint8_t>(len, 0)).first;
        if (capture) capture->flags(PlanOp::FlagsZeros, base, len);
      }
      if (it != s.constant_cells.end()) cells = &it->second;
    }
    const int64_t undo = static_cast<int64_t>(s.undo.size());
    const uint32_t pos_offset =
        s.building ? static_cast<uint32_t>(s.building->inplace_pos.size()) : 0;
    const auto write = [&](int64_t i, int64_t at) {
      if (write_const) {
        // Nothing to undo: this write never reaches backward() or the
        // stream, so its old value is never needed.
      } else if (s.building) {
        Stream& st = *s.building;
        st.inplace_pos.push_back(static_cast<int32_t>(at));
        st.inplace_old.push_back(values[at]);
      } else {
        s.undo.push_back(static_cast<double>(at));
        s.undo.push_back(values[at]);
      }
      values[at] = source[i];
      // A varying write selector is guarded by FrozenInPlace. If it changes,
      // recording restarts before any dependent folded read can be reused.
      if (cells)
        (*cells)[static_cast<size_t>(at)] =
            rhs_constant || (rhs_cells && (*rhs_cells)[static_cast<size_t>(i)]);
    };
    index_positions(spec, c, true, write);
    if (capture)
      capture->write(
          n, op, c, base, rhs, write_const, cells != nullptr, rhs_constant,
          rhs_cells != nullptr, s.building->inplace_pos.data() + pos_offset,
          write_const ? 0 : s.building->inplace_pos.size() - pos_offset);
    if (!s.building)
      s.records.push_back(Record{Record::InPlace, n.site, undo, base, rhs});
    if (write_const) return;
    if (s.building) {
      Stream& st = *s.building;
      FrozenInPlace fi;
      fi.base = values;
      fi.rhs = materialize(rhs, c.in[layout.rhs].len);
      st.inplace_base_len.push_back(len);
      fi.old_offset = pos_offset;
      fi.pos_offset = pos_offset;
      fi.pos_count = static_cast<uint32_t>(st.inplace_pos.size()) - pos_offset;
      fi.sel_offset = static_cast<uint32_t>(st.inplace_sel_ptr.size());
      for (int k = 1; k < layout.rhs; ++k) {
        if (is_const(s.bindings[op.in[k]])) continue;
        double* src = materialize(s.bindings[op.in[k]], c.in[k].len);
        for (int64_t i = 0; i < c.in[k].len; ++i) {
          st.inplace_sel_ptr.push_back(src + i);
          st.inplace_sel_snapshot.push_back(src[i]);
        }
      }
      fi.sel_count =
          static_cast<uint32_t>(st.inplace_sel_ptr.size()) - fi.sel_offset;
      fi.site = n.site;
      st.inplace_adj_version.push_back(base);
      st.inplace_adj_version.push_back(rhs);
      const uint32_t idx = static_cast<uint32_t>(st.inplaces.size());
      st.program.push_back(StreamInstr{StreamInstr::InPlace, idx});
      st.inplaces.push_back(fi);
    }
  }

  void log_guard_if(const double* a, bool decision) {
    Stream& st = *s.building;
    st.program.push_back(StreamInstr{
        StreamInstr::GuardIf, static_cast<uint32_t>(st.guards_if.size())});
    st.guards_if.push_back(FrozenGuardIf{a, decision});
  }

  void log_guard_for(const double* a, const double* b, double va, double vb) {
    Stream& st = *s.building;
    st.program.push_back(StreamInstr{
        StreamInstr::GuardFor, static_cast<uint32_t>(st.guards_for.size())});
    st.guards_for.push_back(FrozenGuardFor{a, b, va, vb});
  }

  void bind_iterator(const Node& n, double at, bool constant) {
    if (n.storage == Node::Transient) {
      const int64_t version = s.loop_version[n.loop_index];
      double* cell = s.versions[static_cast<size_t>(version)].value;
      *cell = at;
      s.bindings[n.iterator] = version;
      s.versions[static_cast<size_t>(version)].constant = constant;
      if (s.building && !constant) {
        Stream& st = *s.building;
        const uint32_t idx = static_cast<uint32_t>(st.sets.size());
        st.program.push_back(StreamInstr{StreamInstr::Set, idx});
        st.sets.push_back(FrozenSet{cell, at});
      }
      return;
    }
    double* cell = s.arena.allocate(1);
    *cell = at;
    s.bindings[n.iterator] = make_version(cell, -1, constant);
  }

  Flow forward(const Node& n) { return run(n); }

  // Keep the original tree path inlined when sharing leaf execution with
  // the compiled recorder; outlining this helper slows non-frame recording.
  __attribute__((always_inline)) void execute_kernel(const Node& n) {
    const Op& op = p.body.ops[n.op];
    KernelCtx& c = s.ctx[n.site];
    if (s.observable[n.site]) observe();
    if (n.invariant_loop >= 0 &&
        s.node_generation[n.site] == s.loop_generation[n.invariant_loop]) {
      if (n.active) {
        reuse_invariant_primal(n, op, c);
        ++s.effects;
        return;
      }
      s.bindings[op.out] = s.node_version[n.site];
      if (op.out2 >= 0) s.bindings[op.out2] = s.node_version2[n.site];
      return;
    }
    switch (n.storage) {
      case Node::Transient:
        run_transient(n, op, c);
        break;
      case Node::Retained:
        run_retained(n, op, c);
        break;
      case Node::InPlace:
        run_in_place(n, op, c);
        break;
    }
    ++s.effects;
    if (n.invariant_loop >= 0) {
      s.node_generation[n.site] = s.loop_generation[n.invariant_loop];
      s.node_version[n.site] = s.bindings[op.out];
      if (op.out2 >= 0) s.node_version2[n.site] = s.bindings[op.out2];
    }
  }

  void execute_alias(const Node& n) {
    ++s.effects;
    s.bindings[n.dst] = s.bindings[n.src];
    s.versions[static_cast<size_t>(s.bindings[n.src])].owner = -1;
  }

  void execute_target(const Node& n) {
    ++s.effects;
    s.target_refs.push_back(s.bindings[n.src]);
    if (s.building) {
      Stream& st = *s.building;
      st.program.push_back(StreamInstr{
          StreamInstr::Tgt, static_cast<uint32_t>(st.targets.size())});
      st.targets.push_back(FrozenTarget{value(n.src), -1});
      st.target_adj_version.push_back(s.bindings[n.src]);
    }
  }

  Flow run(const Node& n) {
    ++s.visits;
    switch (n.kind) {
      case Node::Sequence:
        for (const auto& child : n.children) {
          const Flow flow = forward(child);
          if (flow != Normal) return flow;
        }
        return Normal;
      case Node::KernelCall:
        execute_kernel(n);
        return Normal;
      case Node::Alias:
        execute_alias(n);
        return Normal;
      case Node::If: {
        const double* cond = value(n.condition);
        const size_t arm = cond[0] != 0.0 ? 0 : 1;
        if (s.building && !is_const(s.bindings[n.condition]))
          log_guard_if(cond, arm == 0);
        return forward(n.children[arm]);
      }
      case Node::For: {
        ++s.loop_generation[n.loop_index];
        const double lo = value(n.lower)[0], hi = value(n.upper)[0];
        if (!std::isfinite(lo) || !std::isfinite(hi) || std::trunc(lo) != lo ||
            std::trunc(hi) != hi || lo < std::numeric_limits<int32_t>::min() ||
            hi < std::numeric_limits<int32_t>::min() ||
            lo > std::numeric_limits<int32_t>::max() ||
            hi > std::numeric_limits<int32_t>::max())
          throw std::logic_error("structured loop invalid integer bounds");
        const int64_t count = hi >= lo ? static_cast<int64_t>(hi - lo) + 1 : 0;
        const bool bounds_const =
            is_const(s.bindings[n.lower]) && is_const(s.bindings[n.upper]);
        if (s.building && !bounds_const)
          log_guard_for(value(n.lower), value(n.upper), lo, hi);
        const bool marked = s.building && n.loop_index == p.outer_loop_index;
        bool framed = marked && s.frames;
        if (framed) seal_frame(s);
        const int64_t prefix = marked && !framed && count > kReservePrefixTrips
                                   ? kReservePrefixTrips
                                   : 0;
        RecordingPoolSizes pools_before;
        if (prefix > 0) pools_before = recording_pool_sizes(*s.building);
        for (int64_t i = 0; i < count; ++i) {
          Flow flow;
          const double at = lo + static_cast<double>(i);
          if (framed && instance_trip(at, flow, [&]() {
                bind_iterator(n, at, bounds_const);
                const Flow recorded = recording_forward(n.children[0], 0);
                seal_frame(s);
                return recorded;
              })) {
            if (flow == Break) break;
            continue;
          }
          if (framed) begin_trip();
          bind_iterator(n, at, bounds_const);
          if (capture && bounds_const)
            capture->outer_iterate(value(n.iterator));
          flow = framed ? recording_forward(n.children[0], 0)
                        : forward(n.children[0]);
          if (framed) end_trip(flow);
          if (flow == Break) break;
          if (i + 1 == prefix) {
            if (prefer_frames(s, count, prefix)) {
              if (s.diagnostics)
                emit_diagnostic("stanli_structured frame_selection: sampled=" +
                                std::to_string(prefix));
              s.frames = std::make_unique<FrameTape>();
              seal_frame(s);
              framed = true;
            } else {
              reserve_remaining_trips(*s.building, pools_before,
                                      recording_pool_sizes(*s.building), prefix,
                                      count - prefix);
            }
          }
        }
        if (framed) end_loop();
        return Normal;
      }
      case Node::While: {
        ++s.loop_generation[n.loop_index];
        const bool framed =
            s.frames && s.building && n.loop_index == p.outer_loop_index;
        if (framed) seal_frame(s);
        for (;;) {
          Flow flow;
          if (framed && instance_trip(0, flow, [&]() {
                if (recording_forward(n.children[0], 1) == Break) return Break;
                const double* cond = value(n.condition);
                if (!is_const(s.bindings[n.condition]))
                  log_guard_if(cond, cond[0] != 0.0);
                if (cond[0] == 0.0) return Break;
                const Flow recorded = recording_forward(n.children[1], 0);
                seal_frame(s);
                return recorded;
              })) {
            if (flow == Break) break;
            continue;
          }
          if (framed) begin_trip();
          if ((framed ? recording_forward(n.children[0], 1)
                      : forward(n.children[0])) == Break)
            break;
          const double* cond = value(n.condition);
          const bool taken = cond[0] != 0.0;
          if (s.building && !is_const(s.bindings[n.condition]))
            log_guard_if(cond, taken);
          else if (capture)
            capture->decide(cond, taken);
          if (!taken) break;
          flow = framed ? recording_forward(n.children[1], 0)
                        : forward(n.children[1]);
          if (framed) end_trip(flow);
          if (flow == Break) break;
        }
        if (framed) end_loop();
        return Normal;
      }
      case Node::Break:
        ++s.effects;
        return Break;
      case Node::Continue:
        ++s.effects;
        return Continue;
      case Node::Target:
        execute_target(n);
        return Normal;
    }
    throw std::logic_error("invalid structured node");
  }

  void backward() {
    int64_t undo_end = static_cast<int64_t>(s.undo.size());
    for (size_t i = s.records.size(); i-- > 0;) {
      const Record& r = s.records[i];
      switch (r.kind) {
        case Record::Kernel: {
          const Node& n = *s.sites[r.site];
          const Op& op = p.body.ops[n.op];
          KernelCtx& c = s.ctx[r.site];
          for (int k = 0; k < op.n_in; ++k) {
            const int64_t v = s.handles[static_cast<size_t>(r.handles + k)];
            c.in[k].data = s.versions[static_cast<size_t>(v)].value;
            c.in_adj[k].data = adj(v);
          }
          double* block = s.versions[static_cast<size_t>(r.out)].value;
          c.out.data = block;
          c.out_adj_vec.data = adj(r.out);
          const bool reuse_primal = n.reuse_primal_output && s.reuse_primals;
          if (reuse_primal) {
            c.scratch = nullptr;
            if (c.dyn_lengths) apply_dynamic_length(c);
            if (c.out.len == 1) c.out_adj = c.out_adj_vec.data[0];
            n.backward(c);
            break;
          }
          block += p.body.slots[op.out].len;
          if (op.out2 >= 0) {
            c.out2.data = block;
            c.out2_adj = *adj(r.out + 1);
            block += c.out2.len;
          }
          c.scratch = block;
          if (c.dyn_lengths) apply_dynamic_length(c);
          if (c.out.len == 1) c.out_adj = c.out_adj_vec.data[0];
          n.backward(c);
          break;
        }
        case Record::InPlace: {
          double* values = s.versions[static_cast<size_t>(r.out)].value;
          double* adj_base = adj(r.out);
          double* adj_rhs = adj(r.other);
          const int64_t count = (undo_end - r.handles) / 2;
          for (int64_t k = count; k-- > 0;) {
            const size_t entry = static_cast<size_t>(r.handles + 2 * k);
            const int64_t at = static_cast<int64_t>(s.undo[entry]);
            if (adj_base) {
              if (adj_rhs) adj_rhs[k] += adj_base[at];
              adj_base[at] = 0;
            }
            values[at] = s.undo[entry + 1];
          }
          undo_end = r.handles;
          break;
        }
        case Record::Copy: {
          double* from = adj(r.out);
          double* to = adj(r.other);
          const Op& op = p.body.ops[s.sites[r.site]->op];
          const int64_t len = p.body.slots[op.in[0]].len;
          if (from && to)
            for (int64_t k = 0; k < len; ++k) from[k] += to[k];
          break;
        }
      }
    }
  }
};

Execution::Flow Execution::recording_forward(const Node& root, size_t which) {
  if (!compiled_recording()) return forward(root);
  auto& owned = recording[which];
  if (!owned) {
    owned = std::make_unique<RecordingProgram>(root, s);
    if (s.diagnostics)
      emit_diagnostic("stanli_structured compiled_recording: instructions=" +
                      std::to_string(owned->code.size()));
  }
  const size_t pc = dispatch<false>(*owned, 0, 0, nullptr);
  return pc == RecordingProgram::exit_break      ? Break
         : pc == RecordingProgram::exit_continue ? Continue
                                                 : Normal;
}

template <bool Trace>
size_t Execution::dispatch(RecordingProgram& program, size_t pc, size_t stop,
                           DataLoopTrace* trace) {
  const size_t end = Trace ? stop : program.code.size();
  while (pc < end) {
    auto& instruction = program.code[pc];
    if constexpr (Trace) ++trace->executed;
    switch (instruction.kind) {
      case RecordingProgram::DataKernel: {
        const Node& n = *instruction.node;
        const auto& op = p.body.ops[n.op];
        if constexpr (Trace) trace_inputs(program, *trace, op);
        auto& context = s.ctx[n.site];
        for (int k = 0; k < op.n_in; ++k) context.in[k].data = value(op.in[k]);
        n.forward(context);
        if (capture) capture->kernel(n, op, context);
        ++s.effects;
        if (!instruction.jump) {
          const auto version = s.node_version[n.site];
          s.bindings[op.out] = version;
          s.versions[static_cast<size_t>(version)].constant = 1;
          instruction.jump = 1;
        }
        if constexpr (Trace) trace_cells(program, *trace, n, op.out);
        ++pc;
        break;
      }
      case RecordingProgram::DataBranchFresh:
      case RecordingProgram::DataBranch: {
        const Node& n = *instruction.node;
        const auto& op = p.body.ops[n.op];
        if constexpr (Trace) trace_inputs(program, *trace, op);
        auto& context = s.ctx[n.site];
        for (int k = 0; k < op.n_in; ++k) context.in[k].data = value(op.in[k]);
        n.forward(context);
        if (capture) {
          capture->kernel(n, op, context);
          capture->decide(context.out.data, context.out.data[0] != 0.0);
        }
        ++s.effects;
        if (instruction.kind == RecordingProgram::DataBranchFresh) {
          const auto version = s.node_version[n.site];
          s.bindings[op.out] = version;
          s.versions[static_cast<size_t>(version)].constant = 1;
          instruction.kind = RecordingProgram::DataBranch;
        }
        if constexpr (Trace) trace_cells(program, *trace, n, op.out);
        pc = context.out.data[0] != 0.0 ? pc + 2 : instruction.jump;
        break;
      }
      case RecordingProgram::DataIndex: {
        const Node& n = *instruction.node;
        const auto& op = p.body.ops[n.op];
        if constexpr (Trace) trace_inputs(program, *trace, op);
        auto& context = s.ctx[n.site];
        for (int k = 0; k < op.n_in; ++k) context.in[k].data = value(op.in[k]);
        const bool prepared = instruction.jump != 0;
        if (!prepared) {
          n.forward(context);
          const auto version = s.node_version[n.site];
          s.bindings[op.out] = version;
          s.versions[static_cast<size_t>(version)].constant = 1;
          instruction.jump = 1;
        } else {
          // Refreshing bindings above also handles aliases and frame
          // compaction.
          prepared_index_read(*static_cast<const DynamicIndexSpec*>(op.udata),
                              context);
        }
        if (capture) capture->kernel(n, op, context, prepared);
        ++s.effects;
        if constexpr (Trace) trace_cells(program, *trace, n, op.out);
        ++pc;
        break;
      }
      case RecordingProgram::Kernel:
        if constexpr (Trace)
          trace_kernel(program, *trace, pc);
        else
          execute_kernel(*instruction.node);
        ++pc;
        break;
      case RecordingProgram::Alias:
        if constexpr (Trace)
          trace_alias(program, *trace, pc);
        else
          execute_alias(*instruction.node);
        ++pc;
        break;
      case RecordingProgram::Target:
        if constexpr (Trace)
          trace_target(program, *trace, pc);
        else
          execute_target(*instruction.node);
        ++pc;
        break;
      case RecordingProgram::Leaf:
        if constexpr (Trace) trace->ok = false;
        (void)run(*instruction.node);
        ++pc;
        break;
      case RecordingProgram::Branch:
      case RecordingProgram::WhileTest: {
        const Node& n = *instruction.node;
        if constexpr (Trace) trace_condition(program, *trace, n.condition);
        const double* condition = value(n.condition);
        const bool taken = condition[0] != 0.0;
        if (s.building && !is_const(s.bindings[n.condition]))
          log_guard_if(condition, taken);
        else if (capture)
          capture->decide(condition, taken);
        pc = taken ? pc + 1 : instruction.jump;
        break;
      }
      case RecordingProgram::MemoForEnter:
        if constexpr (!Trace) {
          const size_t next = memo_enter(program, pc);
          if (next != no_memo) {
            pc = next;
            break;
          }
        }
        [[fallthrough]];
      case RecordingProgram::ForEnter: {
        const Node& n = *instruction.node;
        ++s.loop_generation[n.loop_index];
        if constexpr (Trace) trace_bump(*trace, n.loop_index);
        const double lo = value(n.lower)[0], hi = value(n.upper)[0];
        if (!std::isfinite(lo) || !std::isfinite(hi) || std::trunc(lo) != lo ||
            std::trunc(hi) != hi || lo < std::numeric_limits<int32_t>::min() ||
            hi < std::numeric_limits<int32_t>::min() ||
            lo > std::numeric_limits<int32_t>::max() ||
            hi > std::numeric_limits<int32_t>::max())
          throw std::logic_error("structured loop invalid integer bounds");
        auto& cursor = program.cursors[n.loop_index];
        cursor.lower = lo;
        cursor.count = hi >= lo ? static_cast<int64_t>(hi - lo) + 1 : 0;
        cursor.iteration = 0;
        cursor.constant =
            is_const(s.bindings[n.lower]) && is_const(s.bindings[n.upper]);
        if constexpr (Trace) {
          trace_condition(program, *trace, n.lower);
          trace_condition(program, *trace, n.upper);
        }
        if (s.building && !cursor.constant)
          log_guard_for(value(n.lower), value(n.upper), lo, hi);
        else if (capture)
          capture->bounds(n.loop_index, value(n.lower), value(n.upper),
                          cursor.count);
        if (cursor.count) {
          bind_iterator(n, lo, cursor.constant);
          if (capture && cursor.constant)
            capture->iterate(value(n.iterator), n.loop_index, 0);
          if constexpr (Trace) trace_cells(program, *trace, n, n.iterator);
          ++pc;
        } else {
          pc = instruction.jump;
        }
        break;
      }
      case RecordingProgram::ForNext: {
        const Node& n = *instruction.node;
        auto& cursor = program.cursors[n.loop_index];
        if (++cursor.iteration < cursor.count) {
          bind_iterator(n, cursor.lower + static_cast<double>(cursor.iteration),
                        cursor.constant);
          if (capture && cursor.constant)
            capture->iterate(value(n.iterator), n.loop_index, cursor.iteration);
          if constexpr (Trace) trace_cells(program, *trace, n, n.iterator);
          pc = instruction.jump;
        } else {
          ++pc;
        }
        break;
      }
      case RecordingProgram::DataForNext: {
        // ForEnter already bound this unique, constant transient iterator.
        // Frame compaction preserves workspace and remaps both its handles.
        const Node& n = *instruction.node;
        auto& cursor = program.cursors[n.loop_index];
        if (++cursor.iteration < cursor.count) {
          s.workspace[n.workspace] =
              cursor.lower + static_cast<double>(cursor.iteration);
          if (capture)
            capture->iterate(&s.workspace[n.workspace], n.loop_index,
                             cursor.iteration);
          if constexpr (Trace) trace_cells(program, *trace, n, n.iterator);
          pc = instruction.jump;
        } else {
          ++pc;
        }
        break;
      }
      case RecordingProgram::MemoWhileEnter:
        if constexpr (!Trace) {
          const size_t next = memo_enter(program, pc);
          if (next != no_memo) {
            pc = next;
            break;
          }
        }
        [[fallthrough]];
      case RecordingProgram::WhileEnter:
        ++s.loop_generation[instruction.node->loop_index];
        if constexpr (Trace) trace_bump(*trace, instruction.node->loop_index);
        ++pc;
        break;
      case RecordingProgram::ExitJump:
        ++s.effects;
        [[fallthrough]];
      case RecordingProgram::Jump:
        pc = instruction.jump;
        break;
    }
  }
  return pc;
}

#include "structured_memo_run.inc"

void collect_live_ranges(LoopState& s, Stream& st,
                         std::vector<std::pair<const double*, int64_t>>& live) {
  const StructuredLoop& p = s.p;
  const auto note = [&](const double* ptr, int64_t len) {
    if (ptr && len > 0) live.emplace_back(ptr, len);
  };
  for (const auto& f : st.calls) {
    const Node& n = *s.sites[f.site];
    const Op& op = p.body.ops[n.op];
    double** ptrs = st.call_ptrs.data() + f.ptr_offset;
    const auto len_of = [&](int slot, int bit) {
      return (op.dyn_lengths & (1u << bit)) ? op.dyn_capacity
                                            : p.body.slots[slot].len;
    };
    for (int k = 0; k < f.n_in; ++k) note(ptrs[k], len_of(op.in[k], k));
    int next = f.n_in;
    note(ptrs[next++], len_of(op.out, 6));
    if (f.flags & kFrozenCallHasOut2)
      note(ptrs[next++], p.body.slots[op.out2].len);
    note(ptrs[next], n.kernel_scratch);
  }
  for (size_t i = 0; i < st.inplaces.size(); ++i) {
    const auto& fi = st.inplaces[i];
    note(fi.base, st.inplace_base_len[i]);
    note(fi.rhs, static_cast<int64_t>(fi.pos_count));
    for (uint32_t k = 0; k < fi.sel_count; ++k)
      note(st.inplace_sel_ptr[fi.sel_offset + k], 1);
  }
  for (const auto& fc : st.copies) {
    note(fc.src, fc.len);
    note(fc.dst, fc.len);
  }
  for (const auto& g : st.guards_if) note(g.a, 1);
  for (const auto& g : st.guards_for) {
    note(g.a, 1);
    note(g.b, 1);
  }
  for (size_t i = 0; i < st.gathers.size(); ++i) {
    const auto& fg = st.gathers[i];
    note(fg.src, st.gather_src_len[i]);
    note(fg.dst, static_cast<int64_t>(fg.pos_count));
  }
  for (const auto& t : st.targets) note(t.value, 1);
  for (const auto& imp : st.imports) note(imp.dst, imp.len);
  for (size_t i = 0; i < st.output_value.size(); ++i)
    note(st.output_value[i], st.output_len[i]);
}

void compact_snapshot(LoopState& s, ArenaSnapshot& out) {
  Stream& st = *s.building;
  std::vector<std::pair<const double*, int64_t>> live;
  live.reserve(st.call_ptrs.size() + 2 * st.inplaces.size() +
               st.inplace_sel_ptr.size() + 2 * st.copies.size() +
               st.guards_if.size() + 2 * st.guards_for.size() +
               st.targets.size() + st.imports.size() + s.p.outputs.size() +
               2 * st.gathers.size());
  collect_live_ranges(s, st, live);
  std::sort(live.begin(), live.end());
  out.ranges.clear();
  size_t total = 0;
  for (size_t i = 0; i < live.size();) {
    const double* base = live[i].first;
    const double* end = base + live[i].second;
    size_t j = i + 1;
    while (j < live.size() && live[j].first <= end) {
      end = std::max(end, live[j].first + live[j].second);
      ++j;
    }
    const size_t used = static_cast<size_t>(end - base);
    out.ranges.push_back(ArenaSnapshot::Range{base, used, total});
    total += used;
    i = j;
  }
  out.cells.assign(total, 0.0);
  for (const auto& r : out.ranges)
    std::copy_n(r.base, r.used, out.cells.data() + r.offset);
}

struct ArenaBlockRanges {
  std::vector<std::pair<const double*, const double*>> ranges;
  const double* lo = nullptr;
  const double* hi = nullptr;
  bool contains(const void* p) const {
    const auto* dp = static_cast<const double*>(p);
    if (dp < lo || dp >= hi) return false;
    auto it = std::upper_bound(
        ranges.begin(), ranges.end(), dp,
        [](const double* q, const auto& r) { return q < r.first; });
    if (it == ranges.begin()) return false;
    --it;
    return dp >= it->first && dp < it->second;
  }
};

ArenaBlockRanges capture_arena_ranges(const BlockArena& arena) {
  ArenaBlockRanges out;
  out.ranges.reserve(arena.blocks.size());
  for (const auto& b : arena.blocks)
    out.ranges.emplace_back(b.data.data(), b.data.data() + b.capacity);
  std::sort(out.ranges.begin(), out.ranges.end());
  if (!out.ranges.empty()) {
    out.lo = out.ranges.front().first;
    out.hi = out.ranges.back().second;
    for (const auto& r : out.ranges) out.hi = std::max(out.hi, r.second);
  }
  return out;
}

bool check_remap_enabled() {
  return debug_env("STANLI_STRUCTURED_CHECK_REMAP") != nullptr ||
         debug_env("STANLI_STRUCTURED_LOOP_DIAGNOSTICS") != nullptr;
}

void check_no_stale_arena_pointers(Stream& st, const ArenaBlockRanges& ranges) {
  const auto check = [&](const void* p, const char* kind) {
    if (p && ranges.contains(p))
      throw std::logic_error(
          std::string("structured loop freeze left a stale arena pointer in ") +
          kind);
  };
  for (auto* ptr : st.call_ptrs) check(ptr, "call_ptrs");
  for (auto& fi : st.inplaces) {
    check(fi.base, "inplace.base");
    check(fi.rhs, "inplace.rhs");
  }
  for (auto* ptr : st.inplace_sel_ptr) check(ptr, "inplace_sel_ptr");
  for (auto& fc : st.copies) {
    check(fc.src, "copy.src");
    check(fc.dst, "copy.dst");
  }
  for (auto& g : st.guards_if) check(g.a, "guard.a");
  for (auto& g : st.guards_for) {
    check(g.a, "guard.a");
    check(g.b, "guard.b");
  }
  for (auto& fg : st.gathers) {
    check(fg.src, "gather.src");
    check(fg.dst, "gather.dst");
  }
  for (auto& t : st.targets) check(t.value, "target.value");
  for (auto& set : st.sets) check(set.ptr, "set.ptr");
  for (auto& imp : st.imports) check(imp.dst, "import.dst");
  for (auto* ptr : st.output_value) check(ptr, "output_value");
}

template <class T>
struct ArrayIntern {
  std::unordered_map<std::string, uint32_t> table;
  std::vector<T> data;
  uint32_t intern(const T* src, uint32_t count) {
    std::string key(reinterpret_cast<const char*>(src), count * sizeof(T));
    const auto [it, fresh] =
        table.try_emplace(std::move(key), static_cast<uint32_t>(data.size()));
    if (fresh) data.insert(data.end(), src, src + count);
    return it->second;
  }
};

template <class T>
struct Canonical {
  T shift;
  uint32_t offset;
};

template <class T>
Canonical<T> canonicalize_and_intern(ArrayIntern<T>& intern,
                                     std::vector<T>& scratch, const T* src,
                                     uint32_t count) {
  if (count == 0) return {0, 0};
  T mn = src[0];
  for (uint32_t i = 1; i < count; ++i) mn = std::min(mn, src[i]);
  scratch.assign(src, src + count);
  for (T& v : scratch) v -= mn;
  return {mn, intern.intern(scratch.data(), count)};
}

void dedup_gather_positions(Stream& st) {
  ArrayIntern<int64_t> intern;
  std::vector<int64_t> scratch;
  for (auto& fg : st.gathers) {
    const auto c = canonicalize_and_intern(
        intern, scratch, st.gather_pos.data() + fg.pos_offset, fg.pos_count);
    fg.pos_offset = c.offset;
    fg.src += c.shift;
    fg.shift = static_cast<int32_t>(c.shift);
  }
  st.gather_pos = std::move(intern.data);
}

void dedup_inplace_positions(Stream& st) {
  ArrayIntern<int32_t> intern;
  std::vector<int32_t> scratch;
  for (auto& fi : st.inplaces) {
    const auto c = canonicalize_and_intern(
        intern, scratch, st.inplace_pos.data() + fi.pos_offset, fi.pos_count);
    fi.pos_offset = c.offset;
    fi.base += c.shift;
    fi.shift = c.shift;
  }
  st.inplace_pos = std::move(intern.data);
}

struct SelEntry {
  const double* ptr;
  double val;
};

void dedup_inplace_selectors(Stream& st) {
  ArrayIntern<SelEntry> intern;
  std::vector<SelEntry> scratch;
  for (auto& fi : st.inplaces) {
    scratch.resize(fi.sel_count);
    for (uint32_t k = 0; k < fi.sel_count; ++k)
      scratch[k] = SelEntry{st.inplace_sel_ptr[fi.sel_offset + k],
                            st.inplace_sel_snapshot[fi.sel_offset + k]};
    fi.sel_offset = intern.intern(scratch.data(), fi.sel_count);
  }
  st.inplace_sel_ptr.resize(intern.data.size());
  st.inplace_sel_snapshot.resize(intern.data.size());
  for (size_t i = 0; i < intern.data.size(); ++i) {
    st.inplace_sel_ptr[i] = intern.data[i].ptr;
    st.inplace_sel_snapshot[i] = intern.data[i].val;
  }
}

void freeze(LoopState& s) {
  const StructuredLoop& p = s.p;
  Stream& st = *s.building;
  st.adjoint_size = s.adjoint_size;
  st.adjoints.assign(static_cast<size_t>(st.adjoint_size), 0.0);
  const auto adj_of = [&](int64_t version) -> int32_t {
    return static_cast<int32_t>(
        version < 0 ? -1 : s.versions[static_cast<size_t>(version)].adjoint);
  };
  const auto ptr_of = [&](int64_t version) -> double* {
    const int32_t id = adj_of(version);
    if (id >= 0) return st.adjoints.data() + id;
    if (id == -1) return nullptr;
    return pack_import_adjoint(id);
  };
  const auto resolve_pool = [&](std::vector<int64_t>& versions,
                                std::vector<double*>& ptrs) {
    ptrs.resize(versions.size());
    for (size_t i = 0; i < versions.size(); ++i) ptrs[i] = ptr_of(versions[i]);
    std::vector<int64_t>().swap(versions);
  };
  resolve_pool(st.call_adj_version, st.call_adj);
  resolve_pool(st.inplace_adj_version, st.inplace_adj);
  resolve_pool(st.copy_adj_version, st.copy_adj);
  resolve_pool(st.gather_adj_version, st.gather_adj);
  for (size_t i = 0; i < st.targets.size(); ++i)
    st.targets[i].adjoint = adj_of(st.target_adj_version[i]);
  std::vector<int64_t>().swap(st.target_adj_version);

  st.output_value.clear();
  st.output_len.clear();
  st.output_adjoint.clear();
  for (int slot : p.outputs) {
    const int64_t v = s.bindings[slot];
    const int64_t len = p.body.slots[slot].len;
    st.output_value.push_back(len > 0 ? s.versions[static_cast<size_t>(v)].value
                                      : nullptr);
    st.output_len.push_back(len);
    st.output_adjoint.push_back(adj_of(v));
  }
  s.versions.reset();
  decltype(s.constant_cells){}.swap(s.constant_cells);

  compact_snapshot(s, st.arena);
  std::vector<int64_t>().swap(st.inplace_base_len);
  std::vector<int64_t>().swap(st.gather_src_len);
  const bool check_remap = check_remap_enabled();
  const ArenaBlockRanges arena_ranges =
      check_remap ? capture_arena_ranges(s.arena) : ArenaBlockRanges{};
  const auto remap = [&](double* ptr) { return st.arena.remap(ptr); };
  const auto remap_c = [&](const double* ptr) -> const double* {
    return st.arena.remap(const_cast<double*>(ptr));
  };

  for (auto& ptr : st.call_ptrs) ptr = remap(ptr);
  for (auto& fi : st.inplaces) {
    fi.base = remap(fi.base);
    fi.rhs = remap_c(fi.rhs);
  }
  for (auto& ptr : st.inplace_sel_ptr) ptr = remap_c(ptr);
  for (auto& fc : st.copies) {
    fc.src = remap_c(fc.src);
    fc.dst = remap(fc.dst);
  }
  for (auto& g : st.guards_if) g.a = remap_c(g.a);
  for (auto& g : st.guards_for) {
    g.a = remap_c(g.a);
    g.b = remap_c(g.b);
  }
  for (auto& fg : st.gathers) {
    fg.src = remap_c(fg.src);
    fg.dst = remap(fg.dst);
  }
  for (size_t i = 0; i < st.targets.size(); ++i)
    st.targets[i].value = remap_c(st.targets[i].value);
  for (auto& set : st.sets) set.ptr = remap(set.ptr);
  for (auto& imp : st.imports) imp.dst = imp.len ? remap(imp.dst) : nullptr;
  for (auto& ptr : st.output_value) ptr = remap_c(ptr);

  if (check_remap) check_no_stale_arena_pointers(st, arena_ranges);
  s.arena = BlockArena{};
  dedup_gather_positions(st);
  dedup_inplace_positions(st);
  dedup_inplace_selectors(st);
  st.target_work.resize(st.targets.size());

  st.backward_order.reserve(st.program.size());
  for (uint32_t i = 0; i < st.program.size(); ++i) {
    const StreamInstr& instr = st.program[i];
    bool live = false;
    switch (instr.kind) {
      case StreamInstr::Call:
      case StreamInstr::AdjointCall:
        live = (st.calls[instr.index].flags & kFrozenCallActive) != 0;
        break;
      case StreamInstr::InPlace:
      case StreamInstr::Copy:
        live = true;
        break;
      case StreamInstr::Gather:
        live = (st.gathers[instr.index].flags & kFrozenGatherActive) != 0;
        break;
      case StreamInstr::GuardIf:
      case StreamInstr::GuardFor:
      case StreamInstr::Set:
      case StreamInstr::Tgt:
      case StreamInstr::FwdRun:
      case StreamInstr::BwdRun:
        break;
    }
    if (live) st.backward_order.push_back(instr);
  }
  shrink_if_loose(st.backward_order);

  // Smallest first, so a large pool's own reallocation has the freed space
  // from every pool shrunk before it to grow into.
  shrink_if_loose(st.output_value);
  shrink_if_loose(st.output_len);
  shrink_if_loose(st.output_adjoint);
  shrink_if_loose(st.imports);
  shrink_if_loose(st.targets);
  shrink_if_loose(st.sets);
  shrink_if_loose(st.copies);
  shrink_if_loose(st.copy_adj);
  shrink_if_loose(st.guards_if);
  shrink_if_loose(st.guards_for);
  shrink_if_loose(st.gather_pos);
  shrink_if_loose(st.gather_adj);
  shrink_if_loose(st.gathers);
  shrink_if_loose(st.arena.ranges);
  shrink_if_loose(st.inplace_sel_ptr);
  shrink_if_loose(st.inplace_sel_snapshot);
  shrink_if_loose(st.inplace_pos);
  shrink_if_loose(st.inplace_old);
  shrink_if_loose(st.inplace_adj);
  shrink_if_loose(st.inplaces);
  shrink_if_loose(st.call_adj);
  shrink_if_loose(st.calls);
  shrink_if_loose(st.program);
  shrink_if_loose(st.call_ptrs);

  s.stream = std::move(s.building);
  s.building.reset();
}

bool replay_forward(LoopState& s, KernelCtx& ctx) {
  Stream& st = *s.stream;
  const StructuredLoop& p = s.p;
  for (auto& c : s.ctx) c.eval_state = ctx.eval_state;
  for (const auto& imp : st.imports) {
    const double* src = ctx.in[imp.input].data + imp.offset;
    if (imp.data_only) {
      if (!same_import(src, imp.dst, imp.len)) return false;
    } else {
      std::copy_n(src, imp.len, imp.dst);
    }
  }
  for (const auto& instr : st.program) {
    switch (instr.kind) {
      case StreamInstr::AdjointCall:
        break;
      case StreamInstr::Call: {
        const FrozenCall& f = st.calls[instr.index];
        KernelCtx& c = s.ctx[f.site];
        double** ptrs = st.call_ptrs.data() + f.ptr_offset;
        c.n_in = f.n_in;
        switch (f.n_in) {
          case 2:
            c.in[1].data = ptrs[1];
            [[fallthrough]];
          case 1:
            c.in[0].data = ptrs[0];
            break;
          default:
            for (int k = 0; k < f.n_in; ++k) c.in[k].data = ptrs[k];
        }
        c.out.data = ptrs[f.n_in];
        int next = f.n_in + 1;
        if (f.flags & kFrozenCallHasOut2) c.out2.data = ptrs[next++];
        c.scratch = ptrs[next];
        if (c.dyn_lengths) apply_dynamic_length(c);
        s.sites[f.site]->forward(c);
        break;
      }
      case StreamInstr::InPlace: {
        const FrozenInPlace& fi = st.inplaces[instr.index];
        for (uint32_t k = 0; k < fi.sel_count; ++k) {
          const uint32_t at = fi.sel_offset + k;
          if (*st.inplace_sel_ptr[at] != st.inplace_sel_snapshot[at])
            return false;
        }
        double* old = st.inplace_old.data() + fi.old_offset;
        for (uint32_t k = 0; k < fi.pos_count; ++k) {
          const int64_t at = st.inplace_pos[fi.pos_offset + k];
          old[k] = fi.base[at];
          fi.base[at] = fi.rhs[k];
        }
        break;
      }
      case StreamInstr::Copy: {
        const FrozenCopy& fc = st.copies[instr.index];
        std::copy_n(fc.src, fc.len, fc.dst);
        break;
      }
      case StreamInstr::GuardIf: {
        const FrozenGuardIf& g = st.guards_if[instr.index];
        if ((g.a[0] != 0.0) != g.decision) return false;
        break;
      }
      case StreamInstr::GuardFor: {
        const FrozenGuardFor& g = st.guards_for[instr.index];
        if (g.a[0] != g.va || g.b[0] != g.vb) return false;
        break;
      }
      case StreamInstr::Set:
        *st.sets[instr.index].ptr = st.sets[instr.index].value;
        break;
      case StreamInstr::Gather: {
        const FrozenGather& g = st.gathers[instr.index];
        for (uint32_t i = 0; i < g.pos_count; ++i)
          g.dst[i] = g.src[st.gather_pos[g.pos_offset + i]];
        break;
      }
      case StreamInstr::FwdRun: {
        const MicroSpan r = st.fwd_runs[instr.index];
        if (!run_fwd_micros(st.fwd_micro.data() + r.begin,
                            st.fwd_micro.data() + r.end))
          return false;
        break;
      }
      case StreamInstr::Tgt:
      case StreamInstr::BwdRun:
        break;
    }
  }
  int64_t pos = 0;
  for (size_t i = 0; i < st.output_value.size(); ++i) {
    std::copy_n(st.output_value[i], st.output_len[i], ctx.out.data + pos);
    pos += st.output_len[i];
  }
  if (p.has_target) {
    for (size_t i = 0; i < st.targets.size(); ++i)
      st.target_work[i] = *st.targets[i].value;
    ctx.out.data[pos++] = reduce_target(st.target_work, p.compensated_target);
  }
  return true;
}

void replay_backward(LoopState& s, KernelCtx& ctx) {
  Stream& st = *s.stream;
  const StructuredLoop& p = s.p;
  std::fill(st.adjoints.begin(), st.adjoints.end(), 0.0);
  int64_t pos = 0;
  for (size_t i = 0; i < st.output_value.size(); ++i) {
    if (double* a =
            resolve_adjoint(st.output_adjoint[i], st.adjoints.data(), p, ctx))
      for (int64_t k = 0; k < st.output_len[i]; ++k)
        a[k] += ctx.out_adj_vec.data[pos + k];
    pos += st.output_len[i];
  }
  if (p.has_target)
    for (const auto& t : st.targets)
      if (double* a = resolve_adjoint(t.adjoint, st.adjoints.data(), p, ctx))
        *a += ctx.out_adj_vec.data[pos];
  for (size_t oi = st.backward_order.size(); oi-- > 0;) {
    const StreamInstr& instr = st.backward_order[oi];
    switch (instr.kind) {
      case StreamInstr::GuardIf:
      case StreamInstr::GuardFor:
      case StreamInstr::Set:
      case StreamInstr::Tgt:
      case StreamInstr::FwdRun:
        break;
      case StreamInstr::BwdRun: {
        const MicroSpan r = st.bwd_runs[instr.index];
        const BwdMicro* m = st.bwd_micro.data() + r.begin;
        const BwdMicro* end = st.bwd_micro.data() + r.end;
        for (; m != end; ++m) run_bwd_micro(*m);
        break;
      }
      case StreamInstr::AdjointCall:
      case StreamInstr::Call: {
        const FrozenCall& f = st.calls[instr.index];
        KernelCtx& c = s.ctx[f.site];
        double** ptrs = st.call_ptrs.data() + f.ptr_offset;
        double* const* adj = st.call_adj.data() + f.adj_offset;
        c.n_in = f.n_in;
        const auto bind_input = [&](int k) {
          c.in[k].data = ptrs[k];
          c.in_adj[k].data = resolve_pooled_adjoint(adj[k], p, ctx);
        };
        switch (f.n_in) {
          case 2:
            bind_input(1);
            [[fallthrough]];
          case 1:
            bind_input(0);
            break;
          default:
            for (int k = 0; k < f.n_in; ++k) bind_input(k);
        }
        c.out.data = ptrs[f.n_in];
        c.out_adj_vec.data = resolve_pooled_adjoint(adj[f.n_in], p, ctx);
        if (f.flags & kFrozenCallReusePrimal) {
          c.scratch = nullptr;
          if (c.dyn_lengths) apply_dynamic_length(c);
          if (c.out.len == 1 && c.out_adj_vec.data)
            c.out_adj = c.out_adj_vec.data[0];
          s.sites[f.site]->backward(c);
          break;
        }
        int next = f.n_in + 1;
        if (f.flags & kFrozenCallHasOut2) {
          c.out2.data = ptrs[next++];
          double* out2_adj = resolve_pooled_adjoint(adj[f.n_in + 1], p, ctx);
          c.out2_adj = out2_adj ? *out2_adj : 0.0;
        }
        c.scratch = ptrs[next];
        if (c.dyn_lengths) apply_dynamic_length(c);
        if (c.out.len == 1 && c.out_adj_vec.data)
          c.out_adj = c.out_adj_vec.data[0];
        s.sites[f.site]->backward(c);
        break;
      }
      case StreamInstr::InPlace: {
        const FrozenInPlace& fi = st.inplaces[instr.index];
        double* const* adj = st.inplace_adj.data() + instr.index * 2;
        double* adj_base = resolve_pooled_adjoint(adj[0], p, ctx);
        if (adj_base) adj_base += fi.shift;
        double* adj_rhs = resolve_pooled_adjoint(adj[1], p, ctx);
        const double* old = st.inplace_old.data() + fi.old_offset;
        for (uint32_t k = fi.pos_count; k-- > 0;) {
          const int64_t at = st.inplace_pos[fi.pos_offset + k];
          if (adj_base) {
            if (adj_rhs) adj_rhs[k] += adj_base[at];
            adj_base[at] = 0;
          }
          fi.base[at] = old[k];
        }
        break;
      }
      case StreamInstr::Copy: {
        const FrozenCopy& fc = st.copies[instr.index];
        double* const* adj = st.copy_adj.data() + instr.index * 2;
        double* from = resolve_pooled_adjoint(adj[0], p, ctx);
        double* to = resolve_pooled_adjoint(adj[1], p, ctx);
        if (from && to)
          for (int64_t k = 0; k < fc.len; ++k) from[k] += to[k];
        break;
      }
      case StreamInstr::Gather: {
        const FrozenGather& g = st.gathers[instr.index];
        double* const* adj = st.gather_adj.data() + g.adj_offset;
        double* src_adj = resolve_pooled_adjoint(adj[0], p, ctx);
        if (src_adj) src_adj += g.shift;
        double* dst_adj = resolve_pooled_adjoint(adj[1], p, ctx);
        if (src_adj && dst_adj)
          for (uint32_t i = 0; i < g.pos_count; ++i)
            src_adj[st.gather_pos[g.pos_offset + i]] += dst_adj[i];
        break;
      }
    }
  }
}

#include "structured_frames.inc"
#include "structured_instance_run.inc"

KernelState* make_loop_state(const Op& op, const Slot*) {
  return new LoopState(*static_cast<const StructuredLoop*>(op.udata));
}

LoopState& require_state(KernelCtx& ctx) {
  auto* state = static_cast<LoopState*>(ctx.state);
  if (!state || !ctx.udata || &state->p != ctx.udata)
    throw std::logic_error("structured loop has no bound executor state");
  return *state;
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

template <class V>
void emit_pool_bytes(const char* name, const V& v, size_t per_instr = 0) {
  using T = typename V::value_type;
  const size_t bytes = v.size() * sizeof(T);
  std::string line =
      "stanli_structured freeze_bytes: pool=" + std::string(name) +
      " bytes=" + std::to_string(bytes) +
      " capacity=" + std::to_string(v.capacity() * sizeof(T));
  if (per_instr)
    line += " bytes_per_instr=" + std::to_string(bytes / per_instr);
  emit_diagnostic(line);
}

void emit_frozen_sizeof() {
  emit_diagnostic("stanli_structured frozen_sizeof: FrozenCall=" +
                  std::to_string(sizeof(FrozenCall)) +
                  " FrozenInPlace=" + std::to_string(sizeof(FrozenInPlace)) +
                  " FrozenCopy=" + std::to_string(sizeof(FrozenCopy)) +
                  " FrozenGuardIf=" + std::to_string(sizeof(FrozenGuardIf)) +
                  " FrozenGuardFor=" + std::to_string(sizeof(FrozenGuardFor)) +
                  " FrozenTarget=" + std::to_string(sizeof(FrozenTarget)) +
                  " FrozenImport=" + std::to_string(sizeof(FrozenImport)) +
                  " FrozenGather=" + std::to_string(sizeof(FrozenGather)) +
                  " FrozenSet=" + std::to_string(sizeof(FrozenSet)) +
                  " StreamInstr=" + std::to_string(sizeof(StreamInstr)) +
                  " Record=" + std::to_string(sizeof(Record)) +
                  " Version=" + std::to_string(sizeof(Version)));
}

void emit_freeze_breakdown(const LoopState& s) {
  const Stream& st = *s.stream;
  emit_frozen_sizeof();
  const size_t n_call = st.calls.size(), n_inplace = st.inplaces.size(),
               n_copy = st.copies.size(), n_guard_if = st.guards_if.size(),
               n_guard_for = st.guards_for.size(), n_target = st.targets.size(),
               n_set = st.sets.size(), n_gather = st.gathers.size(),
               n_import = st.imports.size(), n_program = st.program.size();
  emit_pool_bytes("program", st.program, n_program);
  emit_pool_bytes("backward_order", st.backward_order, n_program);
  emit_pool_bytes("calls", st.calls, n_call);
  emit_pool_bytes("inplaces", st.inplaces, n_inplace);
  emit_pool_bytes("copies", st.copies, n_copy);
  emit_pool_bytes("guards_if", st.guards_if, n_guard_if);
  emit_pool_bytes("guards_for", st.guards_for, n_guard_for);
  emit_pool_bytes("targets", st.targets, n_target);
  emit_pool_bytes("sets", st.sets, n_set);
  emit_pool_bytes("gathers", st.gathers, n_gather);
  emit_pool_bytes("gather_pos", st.gather_pos, n_gather);
  emit_pool_bytes("gather_adj", st.gather_adj, n_gather);
  emit_pool_bytes("call_ptrs", st.call_ptrs, n_call);
  emit_pool_bytes("call_adj", st.call_adj, n_call);
  emit_pool_bytes("fwd_micro", st.fwd_micro);
  emit_pool_bytes("bwd_micro", st.bwd_micro);
  emit_pool_bytes("fwd_runs", st.fwd_runs);
  emit_pool_bytes("bwd_runs", st.bwd_runs);
  emit_pool_bytes("inplace_pos", st.inplace_pos, n_inplace);
  emit_pool_bytes("inplace_sel_ptr", st.inplace_sel_ptr, n_inplace);
  emit_pool_bytes("inplace_sel_snapshot", st.inplace_sel_snapshot, n_inplace);
  emit_pool_bytes("inplace_adj", st.inplace_adj, n_inplace);
  emit_pool_bytes("copy_adj", st.copy_adj, n_copy);
  emit_pool_bytes("arena_cells", st.arena.cells);
  emit_pool_bytes("arena_ranges", st.arena.ranges);
  emit_pool_bytes("adjoints", st.adjoints);
  emit_pool_bytes("inplace_old", st.inplace_old, n_inplace);
  emit_pool_bytes("target_work", st.target_work, n_target);
  emit_pool_bytes("imports", st.imports, n_import);
  emit_pool_bytes("output_value", st.output_value);
  emit_pool_bytes("output_len", st.output_len);
  emit_pool_bytes("output_adjoint", st.output_adjoint);
  emit_pool_bytes("state_bindings", s.bindings);
  emit_pool_bytes("state_workspace", s.workspace);
  emit_pool_bytes("state_ctx", s.ctx);
  emit_pool_bytes("state_sites", s.sites);
  emit_pool_bytes("state_transient_sites", s.transient_sites);
  emit_pool_bytes("state_transient_loops", s.transient_loops);
  emit_pool_bytes("state_node_generation", s.node_generation);
  emit_pool_bytes("state_node_version", s.node_version);
  emit_pool_bytes("state_node_version2", s.node_version2);
  emit_pool_bytes("state_loop_generation", s.loop_generation);
  emit_pool_bytes("state_loop_version", s.loop_version);
}

void emit_replay_diagnostic(const LoopState& s, bool replayed,
                            size_t instructions, size_t guards, size_t cells,
                            size_t backward) {
  emit_diagnostic(
      "stanli_structured replay: replay=" + std::to_string(replayed ? 1 : 0) +
      " instructions=" + std::to_string(instructions) +
      " guards=" + std::to_string(guards) + " cells=" + std::to_string(cells) +
      " backward=" + std::to_string(backward) +
      " respecialized=" + std::to_string(s.respecialized));
}

// ---- micro-ops in the frozen stream
// ------------------------------------------ After its first successful replay,
// a stream runs runs of scalar kernel calls as micro-ops: the forward from each
// kernel's fwd_micro, the backward from its cached_micro (the executor's
// description of the same backward). Each is built from the context that
// replay_forward or replay_backward would bind, so it reads and writes the same
// cells. Every other instruction keeps its place between runs, so the same
// operations run in the same order and values and adjoints are bitwise
// unchanged.
constexpr size_t kMinStreamMicroRun = 2;

const Kernel* stream_micro_kernel(const LoopState& s, const FrozenCall& f,
                                  uint16_t& opcode) {
  opcode = s.p.body.ops[s.sites[f.site]->op].opcode;
  return find_kernel(opcode);
}

bool stream_fwd_micro(const LoopState& s, const Stream& st, const FrozenCall& f,
                      FwdMicro& m) {
  uint16_t opcode = 0;
  const Kernel* k = stream_micro_kernel(s, f, opcode);
  // A node or table entry whose forward was replaced is not the forward
  // that fwd_micro describes.
  if (!k || !k->fwd_micro || s.sites[f.site]->forward != k->forward ||
      k->fwd_micro_forward != k->forward)
    return false;
  if ((f.flags & kFrozenCallHasOut2) || f.n_in > 2) return false;
  KernelCtx c = s.ctx[f.site];
  if (c.dyn_lengths) return false;
  double* const* ptrs = st.call_ptrs.data() + f.ptr_offset;
  c.n_in = f.n_in;
  for (int i = 0; i < f.n_in; ++i) c.in[i].data = ptrs[i];
  c.out.data = ptrs[f.n_in];
  c.scratch = ptrs[f.n_in + 1];
  if (!k->fwd_micro(c, m)) return false;
  m.opcode = opcode;
  return true;
}

// Appends the call's backward micro-ops in the kernel's order and returns
// true, or appends nothing and returns false.
bool stream_bwd_micros(const LoopState& s, const Stream& st,
                       const FrozenCall& f, std::vector<BwdMicro>& out) {
  uint16_t opcode = 0;
  const Kernel* k = stream_micro_kernel(s, f, opcode);
  if (!k || !k->cached_micro || s.sites[f.site]->backward != k->backward ||
      k->cached_micro_backward != k->backward)
    return false;
  if ((f.flags & kFrozenCallHasOut2) || !(f.flags & kFrozenCallActive))
    return false;
  if (opcode == OP_INDEX && s.p.body.has_mutable_idata()) return false;
  const bool reuse = (f.flags & kFrozenCallReusePrimal) != 0;
  if (reuse && k->scratch_size) return false;
  KernelCtx c = s.ctx[f.site];
  if (c.dyn_lengths) return false;
  double* const* ptrs = st.call_ptrs.data() + f.ptr_offset;
  double* const* adj = st.call_adj.data() + f.adj_offset;
  // An import's adjoint lives in the outer context of each evaluation
  // (pack_import_adjoint), so a micro-op cannot hold its address.
  const auto tagged = [](const double* p) {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{1}) != 0;
  };
  double* seed = adj[f.n_in];
  if (!seed || tagged(seed)) return false;
  c.n_in = f.n_in;
  for (int i = 0; i < f.n_in; ++i) {
    if (tagged(adj[i]) || adj[i] == seed) return false;
    c.in[i].data = ptrs[i];
    c.in_adj[i].data = adj[i];
  }
  c.out.data = ptrs[f.n_in];
  c.out_adj_vec.data = seed;
  c.scratch = reuse ? nullptr : ptrs[f.n_in + 1];
  const size_t before = out.size();
  bool ok = k->cached_micro(c, out);
  // The kernel reads its seed once; a micro-op rereads it, so no micro-op
  // of the call may write it.
  for (size_t i = before; ok && i < out.size(); ++i) ok = out[i].dst != seed;
  if (!ok) {
    out.resize(before);
    return false;
  }
  for (size_t i = before; i < out.size(); ++i) out[i].opcode = opcode;
  return true;
}

template <class... V>
size_t stream_bytes(const V&... v) {
  return ((v.size() * sizeof(typename V::value_type)) + ...);
}

void build_stream_micros(LoopState& s) {
  Stream& st = *s.stream;
  // One attempt per stream, whether or not it fuses anything.
  st.micro_built = true;
  st.logical_instructions = st.program.size();
  st.logical_backward = st.backward_order.size();
  const auto is_call = [](const StreamInstr& instr) {
    return instr.kind == StreamInstr::Call ||
           instr.kind == StreamInstr::AdjointCall;
  };
  const auto call_opcode = [&](const StreamInstr& instr) {
    const FrozenCall& f = st.calls[instr.index];
    return s.p.body.ops[s.sites[f.site]->op].opcode;
  };
  // Per opcode: forward calls, fused; backward calls, fused.
  std::map<uint16_t, std::array<size_t, 4>> histogram;
  const auto count = [&](const StreamInstr& instr, int column) {
    if (s.diagnostics && instr.kind == StreamInstr::Call)
      ++histogram[call_opcode(instr)][column];
  };
  size_t fused_adjoint_calls = 0, fused_reused_primals = 0;
  const auto count_bwd = [&](const StreamInstr& instr, int column) {
    if (!s.diagnostics || !is_call(instr)) return;
    ++histogram[call_opcode(instr)][column];
    if (column != 3) return;
    fused_adjoint_calls += instr.kind == StreamInstr::AdjointCall;
    fused_reused_primals +=
        (st.calls[instr.index].flags & kFrozenCallReusePrimal) != 0;
  };
  try {
    std::vector<FwdMicro> fwd;
    std::vector<MicroSpan> fwd_runs;
    std::vector<StreamInstr> program, pending;
    program.reserve(st.program.size());
    size_t run_start = 0;
    const auto close_fwd = [&] {
      if (fwd.size() - run_start >= kMinStreamMicroRun) {
        program.push_back(StreamInstr{StreamInstr::FwdRun,
                                      static_cast<uint32_t>(fwd_runs.size())});
        fwd_runs.push_back(MicroSpan{static_cast<uint32_t>(run_start),
                                     static_cast<uint32_t>(fwd.size())});
        for (const StreamInstr& p : pending) count(p, 1);
      } else {
        fwd.resize(run_start);
        program.insert(program.end(), pending.begin(), pending.end());
      }
      pending.clear();
      run_start = fwd.size();
    };
    for (const StreamInstr& instr : st.program) {
      count(instr, 0);
      bool joins = false;
      FwdMicro m{};
      switch (instr.kind) {
        case StreamInstr::GuardIf: {
          const FrozenGuardIf& g = st.guards_if[instr.index];
          m.a = g.a;
          m.kind = kFwdGuardIf;
          m.aux = g.decision ? 1 : 0;
          fwd.push_back(m);
          joins = true;
          break;
        }
        // No forward work: they join a run and leave the program.
        case StreamInstr::Tgt:
        case StreamInstr::AdjointCall:
          joins = true;
          break;
        case StreamInstr::Call:
          if (stream_fwd_micro(s, st, st.calls[instr.index], m)) {
            fwd.push_back(m);
            joins = true;
          }
          break;
        default:
          break;
      }
      if (joins) {
        pending.push_back(instr);
        continue;
      }
      close_fwd();
      program.push_back(instr);
    }
    close_fwd();

    // The backward runs backward_order from its end. Collect the new entries
    // in that execution order, then reverse them.
    std::vector<BwdMicro> bwd;
    std::vector<MicroSpan> bwd_runs;
    std::vector<StreamInstr> reversed;
    reversed.reserve(st.backward_order.size());
    run_start = 0;
    const auto close_bwd = [&] {
      if (bwd.size() - run_start >= kMinStreamMicroRun) {
        reversed.push_back(StreamInstr{StreamInstr::BwdRun,
                                       static_cast<uint32_t>(bwd_runs.size())});
        bwd_runs.push_back(MicroSpan{static_cast<uint32_t>(run_start),
                                     static_cast<uint32_t>(bwd.size())});
        for (const StreamInstr& p : pending) count_bwd(p, 3);
      } else {
        bwd.resize(run_start);
        reversed.insert(reversed.end(), pending.begin(), pending.end());
      }
      pending.clear();
      run_start = bwd.size();
    };
    for (size_t oi = st.backward_order.size(); oi-- > 0;) {
      const StreamInstr& instr = st.backward_order[oi];
      count_bwd(instr, 2);
      if (is_call(instr)) {
        const size_t before = bwd.size();
        if (stream_bwd_micros(s, st, st.calls[instr.index], bwd)) {
          // A call with no micro-op has no backward work, as in the
          // executor (Executor::bind's fused runs).
          if (bwd.size() != before)
            pending.push_back(instr);
          else
            count_bwd(instr, 3);
          continue;
        }
      }
      close_bwd();
      reversed.push_back(instr);
    }
    close_bwd();
    std::vector<StreamInstr> backward(reversed.rbegin(), reversed.rend());
    std::vector<StreamInstr>().swap(reversed);

    // Keep only the calls that either direction still runs as a call.
    constexpr uint32_t kDropped = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> remap(st.calls.size(), kDropped);
    for (const StreamInstr& instr : program)
      if (is_call(instr)) remap[instr.index] = 0;
    for (const StreamInstr& instr : backward)
      if (is_call(instr)) remap[instr.index] = 0;
    std::vector<FrozenCall> calls;
    std::vector<double*> call_ptrs, call_adj;
    for (size_t i = 0; i < st.calls.size(); ++i) {
      if (remap[i] == kDropped) continue;
      FrozenCall f = st.calls[i];
      const size_t out2 = (f.flags & kFrozenCallHasOut2) ? 1 : 0;
      const size_t n_ptrs = f.n_in + 2 + out2;
      const size_t n_adj =
          (f.flags & kFrozenCallActive) ? f.n_in + 1 + out2 : 0;
      double* const* ptrs = st.call_ptrs.data() + f.ptr_offset;
      f.ptr_offset = static_cast<uint32_t>(call_ptrs.size());
      call_ptrs.insert(call_ptrs.end(), ptrs, ptrs + n_ptrs);
      if (n_adj) {
        double* const* adj = st.call_adj.data() + f.adj_offset;
        f.adj_offset = static_cast<uint32_t>(call_adj.size());
        call_adj.insert(call_adj.end(), adj, adj + n_adj);
      } else {
        f.adj_offset = 0;
      }
      remap[i] = static_cast<uint32_t>(calls.size());
      calls.push_back(f);
    }
    for (StreamInstr& instr : program)
      if (is_call(instr)) instr.index = remap[instr.index];
    for (StreamInstr& instr : backward)
      if (is_call(instr)) instr.index = remap[instr.index];
    shrink_if_loose(program);
    shrink_if_loose(fwd);
    shrink_if_loose(bwd);
    shrink_if_loose(fwd_runs);
    shrink_if_loose(bwd_runs);

    const size_t bytes_before = stream_bytes(
        st.program, st.backward_order, st.calls, st.call_ptrs, st.call_adj);
    const size_t calls_before = st.calls.size();
    st.program.swap(program);
    st.backward_order.swap(backward);
    st.calls.swap(calls);
    st.call_ptrs.swap(call_ptrs);
    st.call_adj.swap(call_adj);
    st.fwd_micro.swap(fwd);
    st.bwd_micro.swap(bwd);
    st.fwd_runs.swap(fwd_runs);
    st.bwd_runs.swap(bwd_runs);
    if (!s.diagnostics) return;
    size_t totals[4] = {};
    std::string opcodes;
    for (const auto& entry : histogram) {
      for (int i = 0; i < 4; ++i) totals[i] += entry.second[i];
      opcodes += " " + std::string(opcode_name(entry.first)) + "=" +
                 std::to_string(entry.second[0]) + "/" +
                 std::to_string(entry.second[1]) + "/" +
                 std::to_string(entry.second[2]) + "/" +
                 std::to_string(entry.second[3]);
    }
    emit_diagnostic(
        "stanli_structured micro: fwd_calls=" + std::to_string(totals[0]) +
        " fwd_fused=" + std::to_string(totals[1]) +
        " fwd_runs=" + std::to_string(st.fwd_runs.size()) +
        " fwd_micros=" + std::to_string(st.fwd_micro.size()) + " bwd_calls=" +
        std::to_string(totals[2]) + " bwd_fused=" + std::to_string(totals[3]) +
        " bwd_runs=" + std::to_string(st.bwd_runs.size()) +
        " bwd_micros=" + std::to_string(st.bwd_micro.size()) +
        " bwd_adjoint_calls_fused=" + std::to_string(fused_adjoint_calls) +
        " bwd_reused_primals_fused=" + std::to_string(fused_reused_primals) +
        " program=" + std::to_string(st.program.size()) +
        " backward_order=" + std::to_string(st.backward_order.size()) +
        " calls_before=" + std::to_string(calls_before) +
        " calls_after=" + std::to_string(st.calls.size()) +
        " bytes_before=" + std::to_string(bytes_before) + " bytes_after=" +
        std::to_string(stream_bytes(st.program, st.backward_order, st.calls,
                                    st.call_ptrs, st.call_adj, st.fwd_micro,
                                    st.bwd_micro, st.fwd_runs, st.bwd_runs)));
    // fwd calls/fused/bwd calls/fused for each opcode in the stream.
    emit_diagnostic("stanli_structured micro_opcodes:" + opcodes);
  } catch (const std::bad_alloc&) {
    // Nothing was swapped in: the stream keeps its generic form.
  }
}

// Resets the recorder and binds the initial values, imports and workspace.
void start_recording(LoopState& s, Execution& e, KernelCtx& ctx) {
  const StructuredLoop& p = s.p;
  s.release();
  s.building.reset();
  s.frames.reset();
  if (!s.no_replay) s.building = std::make_unique<Stream>();
  if (s.frame_mode) s.frames = std::make_unique<FrameTape>();
  double* initial = s.arena.allocate(p.initial_size);
  s.initial = initial;
  std::fill_n(initial, p.initial_size, 0.0);
  s.bindings.resize(p.body.slots.size());
  for (size_t slot = 0; slot < p.body.slots.size(); ++slot)
    s.bindings[slot] =
        e.make_version(initial + p.body.slots[slot].offset, -1, true);
  for (const auto& fill : p.fills)
    std::copy(fill.second.begin(), fill.second.end(),
              initial + p.body.slots[fill.first].offset);
  for (size_t ordinal = 0; ordinal < p.imports.size(); ++ordinal) {
    const auto& in = p.imports[ordinal];
    const Slot& slot = p.body.slots[in.slot];
    if (in.input >= ctx.n_in || in.offset > ctx.in[in.input].len ||
        slot.len > ctx.in[in.input].len - in.offset)
      throw std::logic_error("structured import exceeds graph input");
    std::copy_n(ctx.in[in.input].data + in.offset, slot.len,
                initial + slot.offset);
    const int64_t bound = s.bindings[in.slot];
    s.versions[static_cast<size_t>(bound)].adjoint =
        in.active ? -(static_cast<int64_t>(ordinal) + 2) : -1;
    if (!in.data_only) s.versions[static_cast<size_t>(bound)].constant = 0;
    if (s.building)
      s.building->imports.push_back(FrozenImport{
          initial + slot.offset, slot.len, in.input, in.offset, in.data_only});
  }
  for (uint32_t site : s.transient_sites) {
    const Node& n = *s.sites[site];
    const Op& op = p.body.ops[n.op];
    double* w = s.workspace.data() + n.workspace;
    s.node_version[site] = e.make_version(w, -1);
    if (op.out2 >= 0)
      s.node_version2[site] = e.make_version(w + p.body.slots[op.out].len, -1);
  }
  for (const Node* n : s.transient_loops)
    s.loop_version[n->loop_index] =
        e.make_version(s.workspace.data() + n->workspace, -1);
  std::fill(s.node_generation.begin(), s.node_generation.end(), -1);
  std::fill(s.loop_generation.begin(), s.loop_generation.end(), 0);
  s.visits = 0;
  s.reused_primal_cells = 0;
  s.reuse_primals = s.has_reusable_primals;
  if (s.has_reusable_primals) {
    for (const Node* n : s.sites) {
      if (!n || !n->active) continue;
      // Null was the conservative contract during classification. It cannot
      // invalidate reuse elsewhere because every one of this call's inputs
      // was already marked as a historical primal reader.
      if (!n->primal_contract) continue;
      const Op& op = p.body.ops[n->op];
      const Kernel* registered = find_kernel(op.opcode);
      if (op.dyn_lengths || !registered || !registered->backward ||
          !registered->primal_reads || n->backward != registered->backward ||
          n->primal_contract != registered->primal_reads ||
          n->primal_contract_variant != op.variant) {
        s.reuse_primals = false;
        break;
      }
    }
  }
  for (auto& c : s.ctx) c.eval_state = ctx.eval_state;
}

#include "structured_forward_only.inc"

void structured_loop_forward(KernelCtx& ctx) {
  LoopState& s = require_state(ctx);
  const StructuredLoop& p = s.p;
  s.reverse_ready = false;
  s.frame_clone_ready = false;
  // Keep forward replay for data-seeded loops. A varying container carry
  // instead benefits from bounding its full-container recording storage.
  if (ctx.eval_state && ctx.eval_state->no_reverse &&
      (s.no_replay || s.varying_output_carry) && s.bounded_forward_eligible) {
    ForwardLoopExecution{s, ctx}.forward();
    return;
  }
  if (s.frames && !s.frames->ready) s.frames.reset();
  if (s.frames && s.frames->ready) {
    if (frames_forward(s, ctx)) {
      s.reverse_ready = true;
      s.frame_clone_ready = true;
      return;
    }
    s.frames.reset();
    ++s.respecialized;
  }
  if (s.stream && !s.no_replay) {
    if (replay_forward(s, ctx)) {
      s.last_replayed = true;
      s.reverse_ready = true;
      if (s.stream_micros && !s.stream->micro_built) build_stream_micros(s);
      if (s.diagnostics)
        emit_replay_diagnostic(
            s, true, s.stream->instruction_count(),
            s.stream->guards_if.size() + s.stream->guards_for.size(),
            s.stream->arena.cells.size(), s.stream->backward_count());
      return;
    }
    s.stream.reset();
    ++s.respecialized;
  }
  s.last_replayed = false;
  int64_t expected = p.has_target ? 1 : 0;
  for (int slot : p.outputs) expected += p.body.slots[slot].len;
  if (expected != ctx.out.len)
    throw std::logic_error("structured output size mismatch");
  std::unique_ptr<Execution> recorder;
  size_t restarts = 0;
  for (;;) {
    recorder.reset(new Execution{p, s, ctx});
    recorder->instancing = s.frame_instance && restarts == 0;
    start_recording(s, *recorder, ctx);
    try {
      recorder->forward(p.root);
      break;
    } catch (const FrameInstanceRestart&) {
      ++restarts;
    }
  }
  Execution& e = *recorder;
  if (s.frames) {
    if (s.diagnostics) {
      size_t spans = 0, published = 0, indices = 0, index_prepared = 0,
             iterators = 0, branches = 0;
      for (const auto& program : e.recording) {
        if (!program) continue;
        for (const auto& instruction : program->code) {
          const bool data =
              instruction.kind == RecordingProgram::DataKernel ||
              instruction.kind == RecordingProgram::DataIndex ||
              instruction.kind == RecordingProgram::DataBranchFresh ||
              instruction.kind == RecordingProgram::DataBranch;
          spans += data;
          const bool branch =
              instruction.kind == RecordingProgram::DataBranch ||
              instruction.kind == RecordingProgram::DataBranchFresh;
          branches += branch;
          published += branch ? instruction.kind == RecordingProgram::DataBranch
                              : data && instruction.jump != 0;
          iterators += instruction.kind == RecordingProgram::DataForNext;
          indices += instruction.kind == RecordingProgram::DataIndex;
          index_prepared += instruction.kind == RecordingProgram::DataIndex &&
                            instruction.jump != 0;
        }
      }
      size_t memo_candidates = 0, memo_invariants = 0, memo_hits = 0,
             memo_misses = 0, memo_aborted = 0, memo_skipped = 0,
             memo_events = 0, memo_bytes = 0;
      for (const auto& program : e.recording) {
        if (!program) continue;
        for (const auto& candidate : program->candidates) {
          ++memo_candidates;
          memo_invariants += candidate.invariants.size();
          memo_hits += candidate.hits;
          memo_misses += candidate.misses;
          memo_aborted += candidate.aborted;
          memo_skipped += candidate.skipped;
          memo_events += candidate.events;
          for (const auto& bucket : candidate.memos)
            for (const auto& memo : bucket.second)
              memo_bytes +=
                  sizeof(DataLoopMemo) +
                  memo->key.capacity() * sizeof(uint64_t) +
                  (memo->events.capacity() + memo->finals.capacity()) *
                      sizeof(DataLoopMemo::Event) +
                  memo->pool.capacity() * sizeof(double);
        }
      }
      emit_diagnostic("stanli_structured data_loop_memo: memo_candidates=" +
                      std::to_string(memo_candidates) +
                      " memo_invariants=" + std::to_string(memo_invariants) +
                      " memo_hits=" + std::to_string(memo_hits) +
                      " memo_misses=" + std::to_string(memo_misses) +
                      " memo_aborted=" + std::to_string(memo_aborted) +
                      " memo_skipped=" + std::to_string(memo_skipped) +
                      " memo_events=" + std::to_string(memo_events) +
                      " memo_bytes=" + std::to_string(memo_bytes));
      const FrameInstances* in = e.instances.get();
      emit_diagnostic("stanli_structured frame_instances: instantiated=" +
                      std::to_string(in ? in->instantiated : 0) +
                      " fallback=" + std::to_string(in ? in->fallback : 0) +
                      " refused=" + std::to_string(in ? in->refused : 0) +
                      " restarts=" + std::to_string(restarts));
      emit_diagnostic("stanli_structured recording_proofs: data_kernels=" +
                      std::to_string(spans) +
                      " data_published=" + std::to_string(published) +
                      " index_sites=" + std::to_string(indices) +
                      " index_prepared=" + std::to_string(index_prepared) +
                      " data_iterators=" + std::to_string(iterators) +
                      " data_branches=" + std::to_string(branches));
    }
    finish_frames(s, ctx);
    s.reverse_ready = true;
    s.frame_clone_ready = true;
    return;
  }
  int64_t pos = 0;
  for (int slot : p.outputs) {
    std::copy_n(e.value(slot), p.body.slots[slot].len, ctx.out.data + pos);
    pos += p.body.slots[slot].len;
  }
  if (p.has_target) {
    s.target_work.resize(s.target_refs.size());
    for (size_t i = 0; i < s.target_refs.size(); ++i)
      s.target_work[i] =
          s.versions[static_cast<size_t>(s.target_refs[i])].value[0];
    ctx.out.data[pos++] = reduce_target(s.target_work, p.compensated_target);
  }
  if (!s.memo_ready) {
    s.record_arena = std::max(s.record_arena, s.arena.used());
    s.record_versions = std::max(s.version_peak, s.versions.size());
  }
  if (s.report_tape && !s.memo_ready) {
    s.report_tape = false;
    const size_t arena_used = s.arena.used();
    size_t kernel_records = 0, copies = 0, updates = 0;
    for (const auto& r : s.records) {
      kernel_records += r.kind == Record::Kernel;
      copies += r.kind == Record::Copy;
      updates += r.kind == Record::InPlace;
    }
    emit_diagnostic(
        "stanli_structured tape: arena=" + std::to_string(arena_used) +
        " adjoints=" + std::to_string(s.adjoint_size) +
        " versions=" + std::to_string(s.versions.size()) +
        " handles=" + std::to_string(s.handles.size()) + " kernel_records=" +
        std::to_string(kernel_records) + " updates=" + std::to_string(updates) +
        " undo=" + std::to_string(s.undo.size() / 2) +
        " copies=" + std::to_string(copies) +
        " targets=" + std::to_string(s.target_refs.size()) +
        " workspace=" + std::to_string(s.workspace.size()) +
        " reused_primal_cells=" + std::to_string(s.reused_primal_cells) +
        " visits=" + std::to_string(s.visits) +
        " record_arena=" + std::to_string(s.record_arena) +
        " record_versions=" + std::to_string(s.record_versions));
  }
  if (s.building) {
    try {
      freeze(s);
    } catch (...) {
      s.building.reset();
      throw;
    }
    std::vector<int64_t>().swap(s.handles);
    std::vector<double>().swap(s.undo);
    std::vector<Record>().swap(s.records);
    std::vector<int64_t>().swap(s.target_refs);
    release_freed_memory_to_os();
    if (s.stream) s.last_replayed = true;
    if (s.diagnostics && s.stream) emit_freeze_breakdown(s);
  }
  if (s.diagnostics)
    emit_replay_diagnostic(
        s, false, s.stream ? s.stream->instruction_count() : 0,
        s.stream ? s.stream->guards_if.size() + s.stream->guards_for.size() : 0,
        s.stream ? s.stream->arena.cells.size() : 0,
        s.stream ? s.stream->backward_count() : 0);
  s.memo_ready = true;
  s.reverse_ready = true;
}

void structured_loop_backward(KernelCtx& ctx) {
  LoopState& s = require_state(ctx);
  const StructuredLoop& p = s.p;
  if (!s.reverse_ready)
    throw std::logic_error(
        "structured reverse has no successful forward state");
  s.reverse_ready = false;
  s.frame_clone_ready = false;
  if (s.frames && s.frames->ready) {
    frames_backward(s, ctx);
    s.frame_clone_ready = true;
    return;
  }
  if (s.last_replayed) {
    replay_backward(s, ctx);
    return;
  }
  struct Release {
    LoopState& state;
    ~Release() { state.release(); }
  } release{s};
  s.adjoints.assign(static_cast<size_t>(s.adjoint_size), 0.0);
  Execution e{p, s, ctx};
  int64_t pos = 0;
  for (int slot : p.outputs) {
    const int64_t len = p.body.slots[slot].len;
    if (double* a = e.adj(s.bindings[slot]))
      for (int64_t i = 0; i < len; ++i) a[i] += ctx.out_adj_vec.data[pos + i];
    pos += len;
  }
  if (p.has_target)
    for (int64_t ref : s.target_refs)
      if (double* a = e.adj(ref)) *a += ctx.out_adj_vec.data[pos];
  e.backward();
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
