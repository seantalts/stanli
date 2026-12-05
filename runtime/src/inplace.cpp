// Destructive functional updates.
//
// `mu[n] = ...` inside a data-bound loop unrolls into a chain of
// OP_SET_INDEX ops. Each one copies its whole input vector into a fresh
// slot and then pokes one element, so N writes cost O(N^2) time and O(N^2)
// arena. Re-rolling can turn a run into one OP_SET_SLICE(_STRIDED), but a
// chain of those still makes one whole-base copy per slice. Measured on
// radon_county_intercept (N=12,573): 90.5 ms per gradient and 2.58 GB peak
// RSS, against CmdStan's 438 us; Mtbh_model's strided matrix fills are the
// corresponding slice shape.
//
// A write can mutate its input vector directly when nothing later observes
// that vector's pre-write contents. The condition is LAST USE, not single
// use: the read-back `INDEX(mu_n, n)` that immediately follows a write in
// the same lane is an earlier use of the same slot, so a single-use rule
// would refuse exactly the chains that matter. A write qualifies when
//
//   - its input is produced by an op. Fill-backed slots (declared vectors,
//     constants) are written once at bind time, so mutating one would let
//     state leak from one gradient evaluation into the next. The first
//     write of each chain therefore keeps its copy -- one O(N) copy per
//     evaluation, which is the price of the whole chain now.
//   - this op is the last op reading that slot,
//   - neither the input nor the output is a root (read straight from the
//     arena, invisible in the use map) or a parameter, and
//   - the op that produced this version does not reread its output values in
//     reverse (exp does, while a preceding copying store does not), and
//   - no EARLIER reader of that vector needs its values during the reverse
//     sweep. Forward order makes the values those readers see correct, but
//     a backward pass runs after every write has landed: `legacy_bwd_vec_in`
//     (log_sum_exp, softmax, ...) rebuilds its var tape from
//     `ctx.in[0].data` at reverse time, so a destroyed buffer feeds it the
//     wrong numbers. Only ops whose backward moves adjoints and never reads
//     input or output values may precede a destructive write. Found by the
//     corpus A/B: without this, 8 HMM/LDA/mixture models were wrong by up to
//     1.7e+05 relative while every op count looked untouched.
//
// The rewrite makes the op's output slot BE its input slot, so `bind_()`
// gives them one offset with no executor change, and later references to
// the dead output slot are renamed to the input.
#include <stanli/debug_switch.hpp>
#include <stanli/inplace.hpp>
#include <stanli/optable.hpp>

#include <algorithm>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stanli {

namespace {

uint16_t inplace_form(uint16_t opcode) {
  switch (opcode) {
    case OP_SET_INDEX:
      return OP_SET_INDEX_INPLACE;
    case OP_SET_SLICE:
      return OP_SET_SLICE_INPLACE;
    case OP_SET_SLICE_STRIDED:
      return OP_SET_SLICE_STRIDED_INPLACE;
    default:
      return 0;
  }
}

bool is_inplace_store(uint16_t opcode) {
  return opcode == OP_SET_INDEX_INPLACE || opcode == OP_SET_SLICE_INPLACE ||
         opcode == OP_SET_SLICE_STRIDED_INPLACE;
}

// In-place kernels deliberately omit the base copy, so accept only the exact
// contracts the copying kernels implement. Besides making the rewrite fail
// closed on hand-built graphs, the division-form strided bound avoids an
// overflow in start + (len - 1) * stride.
bool valid_store_contract(const Graph& g, const Op& op) {
  if (op.n_in != 2 || op.out2 >= 0 || op.variant != 0 || op.udata != nullptr)
    return false;
  if (op.in[0] < 0 || op.in[1] < 0 || op.out < 0 ||
      op.in[0] >= static_cast<int>(g.slots.size()) ||
      op.in[1] >= static_cast<int>(g.slots.size()) ||
      op.out >= static_cast<int>(g.slots.size()))
    return false;
  const bool inplace = is_inplace_store(op.opcode);
  if (inplace) {
    if (op.out != op.in[0] || op.in[1] == op.in[0] || g.slots[op.out].is_param)
      return false;
  } else if (op.out == op.in[0] || op.out == op.in[1] ||
             g.slots[op.out].is_param ||
             g.slots[op.out].len != g.slots[op.in[0]].len) {
    return false;
  }

  const int64_t base_len = g.slots[op.in[0]].len;
  const int64_t rhs_len = g.slots[op.in[1]].len;
  if (base_len < 0 || rhs_len < 0 || op.idata == nullptr) return false;
  if (op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE) {
    return op.n_idata == 1 && rhs_len == 1 && op.idata[0] >= 0 &&
           static_cast<int64_t>(op.idata[0]) < base_len;
  }
  if (op.opcode == OP_SET_SLICE || op.opcode == OP_SET_SLICE_INPLACE) {
    if (op.n_idata != 1 || op.idata[0] < 0) return false;
    const int64_t start = op.idata[0];
    return start <= base_len && rhs_len <= base_len - start;
  }
  if (op.opcode == OP_SET_SLICE_STRIDED ||
      op.opcode == OP_SET_SLICE_STRIDED_INPLACE) {
    if (op.n_idata != 2 || op.idata[0] < 0 || op.idata[1] <= 0) return false;
    const int64_t start = op.idata[0], stride = op.idata[1];
    if (rhs_len == 0) return start <= base_len;
    return start < base_len && rhs_len - 1 <= (base_len - 1 - start) / stride;
  }
  return false;
}

struct ElemLiveness {
  static constexpr int64_t kMaxTrackedElems = 4096;

  int64_t len = 0;
  bool tracked = false;
  bool all_live = false;
  uint64_t inline_bits = 0;
  std::vector<uint64_t> extra_bits;

  void init(int64_t n, bool track) {
    len = n;
    tracked = track && n > 0 && n <= kMaxTrackedElems;
    all_live = false;
    inline_bits = 0;
    extra_bits.clear();
  }

  void ensure_materialized_all() {
    if (!all_live) return;
    all_live = false;
    if (len <= 64) {
      inline_bits = (len == 64) ? ~uint64_t{0} : ((uint64_t{1} << len) - 1);
      return;
    }
    const size_t words = static_cast<size_t>((len + 63) / 64);
    extra_bits.assign(words, ~uint64_t{0});
    const int rem = static_cast<int>(len % 64);
    if (rem != 0) extra_bits.back() = (uint64_t{1} << rem) - 1;
  }

  void mark_all() {
    all_live = true;
    inline_bits = 0;
    extra_bits.clear();
  }

  void clear_all() {
    all_live = false;
    inline_bits = 0;
    extra_bits.clear();
  }

  bool any_live() const {
    if (all_live) return true;
    if (!tracked) return false;
    if (len <= 64) return inline_bits != 0;
    for (uint64_t w : extra_bits)
      if (w != 0) return true;
    return false;
  }

  bool elem_live(int64_t idx) const {
    if (all_live) return true;
    if (!tracked || idx < 0 || idx >= len) return false;
    if (len <= 64) return (inline_bits & (uint64_t{1} << idx)) != 0;
    const size_t w = static_cast<size_t>(idx >> 6);
    if (w >= extra_bits.size()) return false;
    return (extra_bits[w] & (uint64_t{1} << (idx & 63))) != 0;
  }

  void mark_elem(int64_t idx) {
    if (all_live) return;
    if (!tracked) {
      all_live = true;
      return;
    }
    if (idx < 0 || idx >= len) return;
    if (len <= 64) {
      inline_bits |= (uint64_t{1} << idx);
      return;
    }
    const size_t w = static_cast<size_t>(idx >> 6);
    if (extra_bits.empty())
      extra_bits.assign(static_cast<size_t>((len + 63) / 64), 0);
    extra_bits[w] |= (uint64_t{1} << (idx & 63));
  }

  void clear_elem(int64_t idx) {
    if (!tracked || idx < 0 || idx >= len) return;
    if (all_live) ensure_materialized_all();
    if (len <= 64) {
      inline_bits &= ~(uint64_t{1} << idx);
      return;
    }
    const size_t w = static_cast<size_t>(idx >> 6);
    if (w < extra_bits.size()) extra_bits[w] &= ~(uint64_t{1} << (idx & 63));
  }

  bool any_in_range(int64_t start, int64_t count) const {
    if (count <= 0) return false;
    if (all_live) return true;
    if (!tracked) return false;
    for (int64_t j = 0; j < count; ++j)
      if (elem_live(start + j)) return true;
    return false;
  }

  void mark_range(int64_t start, int64_t count) {
    if (count <= 0 || all_live) return;
    if (!tracked) {
      all_live = true;
      return;
    }
    if (start == 0 && count >= len) {
      mark_all();
      return;
    }
    for (int64_t j = 0; j < count; ++j) mark_elem(start + j);
  }

  void clear_range(int64_t start, int64_t count) {
    if (!tracked || count <= 0) return;
    if (start == 0 && count >= len) {
      clear_all();
      return;
    }
    if (all_live) ensure_materialized_all();
    for (int64_t j = 0; j < count; ++j) clear_elem(start + j);
  }

  bool all_in_range(int64_t start, int64_t count) const {
    for (int64_t j = 0; j < count; ++j)
      if (!elem_live(start + j)) return false;
    return true;
  }

  bool all_strided(int64_t start, int64_t stride, int64_t count) const {
    for (int64_t j = 0; j < count; ++j)
      if (!elem_live(start + j * stride)) return false;
    return true;
  }

  bool any_strided(int64_t start, int64_t stride, int64_t count) const {
    if (count <= 0) return false;
    if (all_live) return true;
    if (!tracked) return false;
    for (int64_t j = 0; j < count; ++j)
      if (elem_live(start + j * stride)) return true;
    return false;
  }

  void mark_strided(int64_t start, int64_t stride, int64_t count) {
    if (count <= 0 || all_live) return;
    if (!tracked) {
      all_live = true;
      return;
    }
    for (int64_t j = 0; j < count; ++j) mark_elem(start + j * stride);
  }

  void clear_strided(int64_t start, int64_t stride, int64_t count) {
    if (!tracked || count <= 0) return;
    if (all_live) ensure_materialized_all();
    for (int64_t j = 0; j < count; ++j) clear_elem(start + j * stride);
  }
};

}  // namespace

// Only ops that cannot throw in forward mode AND whose reverse-mode adjoint
// propagation never multiplies bar(out) by a primal value or derivative
// (so bar(out) == 0 is guaranteed to leave bar(in) unchanged even when inputs
// are NaN, Inf, or out-of-domain, matching Stan Math's tape).
bool is_pure_dce_op(const Op& op) {
  if (op.out < 0 || op.out2 >= 0 || op.udata != nullptr || op.dyn_lengths ||
      op.primal_source >= 0)
    return false;
  for (int j = 0; j < op.n_in; ++j)
    if (op.in[j] == op.out) return false;
  switch (op.opcode) {
    case OP_INDEX:
    case OP_SLICE:
    case OP_SLICE_STRIDED:
    case OP_ADD:
    case OP_SUB:
    case OP_NEG:
    case OP_SUM_VEC:
    case OP_ADD_N:
    case OP_REP_VEC:
    case OP_CONCAT2:
    case OP_TRANSPOSE:
    case OP_COMPARE:
    case OP_SELECT:
      return true;
    default:
      return false;
  }
}

bool backward_ignores_values(uint16_t opcode) {
  return has_op_trait(opcode, op_trait::kBackwardValueFree);
}

int make_inplace_updates(Graph& g, const std::vector<int>& roots) {
  if (debug_env("STANLI_NO_INPLACE")) return 0;

  const int n_slots = static_cast<int>(g.slots.size());
  // Last op index that reads each slot.
  std::vector<int> last_use(n_slots, -1);
  for (size_t i = 0; i < g.ops.size(); ++i) {
    for (int j = 0; j < g.ops[i].n_in; ++j)
      last_use[g.ops[i].in[j]] = static_cast<int>(i);
  }
  std::vector<char> is_root(static_cast<size_t>(n_slots), 0);
  for (int r : roots)
    if (r >= 0 && r < n_slots) is_root[(size_t)r] = 1;
  if (g.result_slot >= 0 && g.result_slot < n_slots)
    is_root[(size_t)g.result_slot] = 1;

  std::vector<int> rename(static_cast<size_t>(n_slots), -1);  // dead -> live
  const auto resolve = [&](int s) {
    if (s < 0 || s >= n_slots) return s;
    const int r = rename[(size_t)s];
    return r < 0 ? s : r;
  };

  // Set once some op that will re-read a slot's values during the reverse
  // sweep has consumed it; from then on that slot may not be destroyed.
  std::vector<char> value_reader(n_slots, 0);
  // A later or pre-existing in-place writer must not make a fill-backed slot
  // look safe on this second, post-reroll pass. Requiring the fresh producer's
  // backward to ignore its output also protects producers such as exp, whose
  // derivative rereads the value a destructive store would replace.
  std::vector<char> output_safe_producer(n_slots, 0);

  int n_rewritten = 0;
  for (size_t i = 0; i < g.ops.size(); ++i) {
    Op& op = g.ops[i];
    // A rewrite earlier in this same scan may have renamed the slot shared by
    // an already-destructive store. Preserve its defining out==in[0]
    // invariant: resolving only the input would leave out naming the dead,
    // zero-length slot. Verify the original alias before canonicalizing so a
    // malformed hand-built op cannot acquire legitimacy from the pass.
    const bool existing_inplace = is_inplace_store(op.opcode);
    const int original_in0 = op.n_in > 0 ? op.in[0] : -1;
    const bool original_inplace_alias =
        existing_inplace && op.out >= 0 && op.out == original_in0;
    for (int j = 0; j < op.n_in; ++j) op.in[j] = resolve(op.in[j]);
    if (original_inplace_alias) op.out = op.in[0];
    const bool valid_existing_inplace =
        !existing_inplace ||
        (original_inplace_alias && valid_store_contract(g, op));
    const auto mark_fresh_output = [&](int out) {
      if (out < 0) return;
      for (int j = 0; j < op.n_in; ++j) {
        if (op.in[j] != out) continue;
        // A known destructive store preserves the safety (or unsafety) of
        // the version it mutates. Any other aliased producer replaces the
        // version with one its own backward may reread, so fail closed.
        const bool known_destructive_store =
            existing_inplace && valid_existing_inplace;
        if (!known_destructive_store) output_safe_producer[out] = 0;
        return;
      }
      output_safe_producer[out] =
          valid_existing_inplace && backward_ignores_values(op.opcode);
    };
    const bool routes_only =
        backward_ignores_values(op.opcode) && valid_existing_inplace;

    const uint16_t inplace_opcode = inplace_form(op.opcode);
    if (inplace_opcode == 0) {
      // Forward-only graphs (write_array) have no reverse sweep, so an OP_LOOP
      // whose carry-in dies here can reuse that buffer for its same-length
      // carry-out instead of allocating a fresh matrix slot per loop (#656).
      if (g.forward_only && op.opcode == OP_LOOP && op.out2 < 0 &&
          op.out >= 0 && !g.slots[op.out].is_param && !g.slots[op.out].pinned &&
          !is_root[(size_t)op.out] && g.slots[op.out].len > 0) {
        int alias = -1;
        for (int j = 0; j < op.n_in; ++j) {
          const int cand = op.in[j];
          if (cand < 0 || cand == op.out || !output_safe_producer[cand] ||
              g.slots[cand].is_param || g.slots[cand].pinned ||
              is_root[(size_t)cand] ||
              g.slots[cand].len != g.slots[op.out].len ||
              last_use[cand] != static_cast<int>(i))
            continue;
          alias = cand;
          break;
        }
        if (alias >= 0) {
          rename[(size_t)op.out] = alias;
          last_use[alias] = std::max(last_use[alias], last_use[op.out]);
          g.slots[op.out].len = 0;
          op.out = alias;
          output_safe_producer[alias] = 1;
          ++n_rewritten;
          continue;
        }
      }
      if (!routes_only)
        for (int j = 0; j < op.n_in; ++j) value_reader[op.in[j]] = 1;
      mark_fresh_output(op.out);
      if (g.forward_only && op.out >= 0 && !g.slots[op.out].is_param &&
          !g.slots[op.out].pinned && !existing_inplace)
        output_safe_producer[op.out] = 1;
      if (op.out2 >= 0) output_safe_producer[op.out2] = 0;
      continue;
    }

    const int vec = op.in[0];
    // The in-place forward overwrites the base before it could finish reading
    // an aliased RHS; reverse would also route into and clear one buffer.
    const bool eligible = valid_store_contract(g, op) && op.in[1] != vec &&
                          output_safe_producer[vec] && !g.slots[vec].is_param &&
                          !is_root[(size_t)vec] && !is_root[(size_t)op.out] &&
                          last_use[vec] == static_cast<int>(i) &&
                          !value_reader[vec];
    if (!eligible) {
      mark_fresh_output(op.out);
      if (op.out2 >= 0) output_safe_producer[op.out2] = 0;
      continue;
    }
    // The renamed slot inherits the original's last use: a read of any
    // link in the chain is a read of the one buffer they now share.
    rename[(size_t)op.out] = vec;
    // A later read of the old output is a read of the shared buffer, so
    // the surviving slot inherits it: the next write in the chain must not
    // treat itself as the last use while that read is still pending.
    last_use[vec] = std::max(last_use[vec], last_use[op.out]);
    // The old output slot is now unreachable: no op writes or reads it,
    // and it was neither a root nor a parameter (checked above), so it
    // needs no arena. Without this the chain still costs O(N^2) memory --
    // bind_() sizes the arenas from slot lengths, not from op references.
    g.slots[op.out].len = 0;
    op.opcode = inplace_opcode;
    op.out = vec;  // out and in[0] are now one slot: one buffer, one adjoint
    ++n_rewritten;
  }
  return n_rewritten;
}

int forward_stores_to_loads(Graph& g, const std::vector<int>& roots) {
  if (debug_env("STANLI_NO_INPLACE")) return 0;

  const size_t n_slots = g.slots.size();
  std::vector<char> is_root(n_slots, 0);
  for (int r : roots)
    if (r >= 0 && static_cast<size_t>(r) < n_slots) is_root[(size_t)r] = 1;
  if (g.result_slot >= 0 && static_cast<size_t>(g.result_slot) < n_slots)
    is_root[(size_t)g.result_slot] = 1;

  // Most recent write to each vector; `observed` once anything but a
  // forwarded read-back has read the vector since.
  struct Store {
    size_t op = 0;
    int elem = 0;
    int value = -1;
    bool live = false;
    bool observed = false;
  };
  std::vector<Store> last_store(n_slots);
  std::vector<int> rename(n_slots, -1);  // load output -> stored value slot
  const auto resolve = [&](int s) {
    if (s < 0 || static_cast<size_t>(s) >= n_slots) return s;
    const int r = rename[(size_t)s];
    return r < 0 ? s : r;
  };

  // A store reads its value, and a copying store also reads its base; an
  // in-place store's base is the vector it writes, not a reader of it.
  const auto observe_store_inputs = [&](const Op& op) {
    for (int j = 0; j < op.n_in; ++j)
      if (op.in[j] >= 0 && op.in[j] != op.out)
        last_store[(size_t)op.in[j]].observed = true;
  };

  std::vector<char> drop(g.ops.size(), 0);
  int removed = 0;
  for (size_t i = 0; i < g.ops.size(); ++i) {
    Op& op = g.ops[i];
    for (int j = 0; j < op.n_in; ++j) op.in[j] = resolve(op.in[j]);

    if (op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE) {
      observe_store_inputs(op);
      // The written vector is op.out (both forms), and the element written
      // is idata[0]. A later write to the same vector supersedes this one.
      Store& prev = last_store[(size_t)op.out];
      if (prev.live && !prev.observed && prev.elem == op.idata[0] &&
          op.opcode == OP_SET_INDEX_INPLACE &&
          g.ops[prev.op].opcode == OP_SET_INDEX_INPLACE) {
        drop[prev.op] = 1;
        ++removed;
      }
      prev = Store{i, op.idata[0], op.in[1], true, false};
      continue;
    }
    if (op.opcode == OP_SET_SLICE || op.opcode == OP_SET_SLICE_INPLACE ||
        op.opcode == OP_SET_SLICE_STRIDED ||
        op.opcode == OP_SET_SLICE_STRIDED_INPLACE) {
      // A destructive slice may cover the cached element. Copying forms
      // have a distinct output and therefore erase nothing in ordinary SSA
      // graphs, but spelling all four contracts keeps this correct for a
      // hand-built graph too.
      observe_store_inputs(op);
      last_store[(size_t)op.out] = Store{};
      continue;
    }
    if (op.opcode == OP_INDEX && op.n_idata == 1) {
      const Store& hit = last_store[(size_t)op.in[0]];
      // Once something else has read the vector, this read belongs to a
      // later loop over it. Forwarding it would give the last lane of the
      // loop that wrote it an outside reader, and re-roll would leave that
      // lane scalar.
      if (hit.live && !hit.observed && hit.elem == op.idata[0] &&
          !is_root[(size_t)op.out]) {
        // Reading back exactly what the last write put there.
        rename[(size_t)op.out] = hit.value;
        drop[i] = 1;
        ++removed;
        continue;
      }
    }
    for (int j = 0; j < op.n_in; ++j)
      if (op.in[j] >= 0) last_store[(size_t)op.in[j]].observed = true;
  }

  // Sweep dead writes: a store whose vector nothing reads afterwards (and
  // which is not a root) computes nothing. Walk backwards so a chain dies
  // from its tail.
  std::vector<char> read_after(g.slots.size(), 0);
  for (size_t k = g.ops.size(); k-- > 0;) {
    if (drop[k]) continue;
    Op& op = g.ops[k];
    const bool is_store =
        op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE ||
        op.opcode == OP_SET_SLICE || op.opcode == OP_SET_SLICE_INPLACE ||
        op.opcode == OP_SET_SLICE_STRIDED ||
        op.opcode == OP_SET_SLICE_STRIDED_INPLACE;
    if (is_store && !read_after[op.out] && !is_root[(size_t)op.out]) {
      drop[k] = 1;
      ++removed;
      continue;
    }
    for (int j = 0; j < op.n_in; ++j) read_after[op.in[j]] = 1;
  }

  if (removed) {
    std::vector<Op> kept;
    kept.reserve(g.ops.size() - (size_t)removed);
    for (size_t i = 0; i < g.ops.size(); ++i)
      if (!drop[i]) kept.push_back(g.ops[i]);
    g.ops = std::move(kept);
  }
  return removed;
}

int elide_dead_element_stores(Graph& g, const std::vector<int>& roots,
                              DeadStoreMode mode) {
  if (debug_env("STANLI_NO_INPLACE")) return 0;
  const bool overwrite_only = mode == DeadStoreMode::OverwriteOnly;

  const size_t n_slots = g.slots.size();
  const size_t n_ops = g.ops.size();
  if (n_ops == 0) return 0;

  // Only allocate per-element bitsets for slots that actually receive an
  // in-place store and fit under ElemLiveness::kMaxTrackedElems. All other
  // slots (including 1M+ scalar temporaries on large unrolls) use 1 byte.
  std::vector<int32_t> track_id(n_slots, -1);
  std::vector<ElemLiveness> tracked;
  // Elements that a later kept store overwrites with no read in between.
  std::vector<ElemLiveness> covered;
  for (size_t i = 0; i < n_ops; ++i) {
    const Op& op = g.ops[i];
    if (is_inplace_store(op.opcode) && valid_store_contract(g, op) &&
        track_id[(size_t)op.out] < 0) {
      const int64_t len = g.slots[(size_t)op.out].len;
      if (len > 0 && len <= ElemLiveness::kMaxTrackedElems) {
        track_id[(size_t)op.out] = static_cast<int32_t>(tracked.size());
        tracked.emplace_back();
        tracked.back().init(len, true);
        covered.emplace_back();
        covered.back().init(len, true);
      }
    }
  }
  if (tracked.empty()) return 0;

  std::vector<char> is_root(n_slots, 0);
  for (int r : roots)
    if (r >= 0 && static_cast<size_t>(r) < n_slots) is_root[(size_t)r] = 1;
  if (g.result_slot >= 0 && static_cast<size_t>(g.result_slot) < n_slots)
    is_root[(size_t)g.result_slot] = 1;

  std::vector<char> slot_live(n_slots, 0);
  const auto mark_all = [&](int s) {
    if (s < 0 || static_cast<size_t>(s) >= n_slots) return;
    const int32_t tid = track_id[(size_t)s];
    if (tid >= 0) {
      tracked[(size_t)tid].mark_all();
      covered[(size_t)tid].clear_all();
    } else
      slot_live[(size_t)s] = 1;
  };
  const auto clear_all = [&](int s) {
    if (s < 0 || static_cast<size_t>(s) >= n_slots) return;
    const int32_t tid = track_id[(size_t)s];
    if (tid >= 0) {
      tracked[(size_t)tid].clear_all();
      covered[(size_t)tid].mark_all();
    } else
      slot_live[(size_t)s] = 0;
  };
  const auto any_live = [&](int s) -> bool {
    if (s < 0 || static_cast<size_t>(s) >= n_slots) return false;
    const int32_t tid = track_id[(size_t)s];
    return tid >= 0 ? tracked[(size_t)tid].any_live()
                    : slot_live[(size_t)s] != 0;
  };
  const auto mark_elem = [&](int s, int64_t idx) {
    if (s < 0 || static_cast<size_t>(s) >= n_slots) return;
    const int32_t tid = track_id[(size_t)s];
    if (tid >= 0) {
      tracked[(size_t)tid].mark_elem(idx);
      covered[(size_t)tid].clear_elem(idx);
    } else
      slot_live[(size_t)s] = 1;
  };
  const auto mark_range = [&](int s, int64_t start, int64_t count) {
    if (s < 0 || static_cast<size_t>(s) >= n_slots || count <= 0) return;
    const int32_t tid = track_id[(size_t)s];
    if (tid >= 0) {
      tracked[(size_t)tid].mark_range(start, count);
      covered[(size_t)tid].clear_range(start, count);
    } else
      slot_live[(size_t)s] = 1;
  };
  const auto mark_strided = [&](int s, int64_t start, int64_t stride,
                                int64_t count) {
    if (s < 0 || static_cast<size_t>(s) >= n_slots || count <= 0) return;
    const int32_t tid = track_id[(size_t)s];
    if (tid >= 0) {
      tracked[(size_t)tid].mark_strided(start, stride, count);
      covered[(size_t)tid].clear_strided(start, stride, count);
    } else
      slot_live[(size_t)s] = 1;
  };

  for (size_t s = 0; s < n_slots; ++s)
    if (is_root[s]) mark_all(static_cast<int>(s));

  const auto valid_index_read = [&](const Op& op) {
    return op.opcode == OP_INDEX && op.n_in == 1 && op.in[0] >= 0 &&
           op.out >= 0 && op.out2 < 0 && !op.dyn_lengths &&
           op.primal_source < 0 && op.n_idata == 1 && op.idata != nullptr &&
           op.idata[0] >= 0 &&
           static_cast<int64_t>(op.idata[0]) < g.slots[(size_t)op.in[0]].len;
  };
  const auto valid_slice_read = [&](const Op& op) {
    if (op.opcode != OP_SLICE || op.n_in != 1 || op.in[0] < 0 || op.out < 0 ||
        op.out2 >= 0 || op.dyn_lengths || op.primal_source >= 0 ||
        op.n_idata != 1 || op.idata == nullptr || op.idata[0] < 0)
      return false;
    const int64_t base_len = g.slots[(size_t)op.in[0]].len;
    const int64_t out_len = g.slots[(size_t)op.out].len;
    return op.idata[0] <= base_len && out_len >= 0 &&
           out_len <= base_len - op.idata[0];
  };
  const auto valid_strided_slice_read = [&](const Op& op) {
    if (op.opcode != OP_SLICE_STRIDED || op.n_in != 1 || op.in[0] < 0 ||
        op.out < 0 || op.out2 >= 0 || op.dyn_lengths || op.primal_source >= 0 ||
        op.n_idata != 2 || op.idata == nullptr || op.idata[0] < 0 ||
        op.idata[1] <= 0)
      return false;
    const int64_t base_len = g.slots[(size_t)op.in[0]].len;
    const int64_t out_len = g.slots[(size_t)op.out].len;
    if (out_len < 0) return false;
    if (out_len == 0) return op.idata[0] <= base_len;
    return op.idata[0] < base_len &&
           out_len - 1 <= (base_len - 1 - op.idata[0]) / op.idata[1];
  };

  std::vector<char> drop(n_ops, 0);
  // Any slot with a surviving in-place store later in the graph must retain
  // its defining producer (e.g. OP_REP_VEC allocating local storage in a
  // reduce_sum callback), even if the surviving stores overwrite every element.
  std::vector<char> has_kept_inplace_store(n_slots, 0);
  int removed = 0;
  for (size_t k = n_ops; k-- > 0;) {
    const Op& op = g.ops[k];
    if (is_inplace_store(op.opcode) && valid_store_contract(g, op)) {
      const int32_t tid = track_id[(size_t)op.out];
      if (tid >= 0) {
        ElemLiveness& dst = tracked[(size_t)tid];
        ElemLiveness& cov = covered[(size_t)tid];
        if (op.opcode == OP_SET_INDEX_INPLACE) {
          const int64_t idx = op.idata[0];
          if (!dst.elem_live(idx) && (!overwrite_only || cov.elem_live(idx))) {
            drop[k] = 1;
            ++removed;
            continue;
          }
          dst.clear_elem(idx);
          cov.mark_elem(idx);
          has_kept_inplace_store[(size_t)op.out] = 1;
          mark_all(op.in[1]);
          continue;
        }
        if (op.opcode == OP_SET_SLICE_INPLACE) {
          const int64_t start = op.idata[0];
          const int64_t count = g.slots[(size_t)op.in[1]].len;
          if (!dst.any_in_range(start, count) &&
              (!overwrite_only || cov.all_in_range(start, count))) {
            drop[k] = 1;
            ++removed;
            continue;
          }
          dst.clear_range(start, count);
          cov.mark_range(start, count);
          has_kept_inplace_store[(size_t)op.out] = 1;
          mark_all(op.in[1]);
          continue;
        }
        if (op.opcode == OP_SET_SLICE_STRIDED_INPLACE) {
          const int64_t start = op.idata[0], stride = op.idata[1];
          const int64_t count = g.slots[(size_t)op.in[1]].len;
          if (!dst.any_strided(start, stride, count) &&
              (!overwrite_only || cov.all_strided(start, stride, count))) {
            drop[k] = 1;
            ++removed;
            continue;
          }
          dst.clear_strided(start, stride, count);
          cov.mark_strided(start, stride, count);
          has_kept_inplace_store[(size_t)op.out] = 1;
          mark_all(op.in[1]);
          continue;
        }
      } else {
        if (!overwrite_only && !slot_live[(size_t)op.out]) {
          drop[k] = 1;
          ++removed;
          continue;
        }
        has_kept_inplace_store[(size_t)op.out] = 1;
        mark_all(op.in[1]);
        continue;
      }
    }
    const bool is_copy_store = op.opcode == OP_SET_INDEX ||
                               op.opcode == OP_SET_SLICE ||
                               op.opcode == OP_SET_SLICE_STRIDED;
    if (is_copy_store && op.out >= 0 && !any_live(op.out) &&
        !is_root[(size_t)op.out] && !has_kept_inplace_store[(size_t)op.out]) {
      drop[k] = 1;
      ++removed;
      continue;
    }
    if (valid_index_read(op)) {
      if (!any_live(op.out) && !is_root[(size_t)op.out] &&
          !has_kept_inplace_store[(size_t)op.out]) {
        drop[k] = 1;
        ++removed;
        continue;
      }
      clear_all(op.out);
      has_kept_inplace_store[(size_t)op.out] = 0;
      mark_elem(op.in[0], op.idata[0]);
      continue;
    }
    if (valid_slice_read(op)) {
      if (!any_live(op.out) && !is_root[(size_t)op.out] &&
          !has_kept_inplace_store[(size_t)op.out]) {
        drop[k] = 1;
        ++removed;
        continue;
      }
      clear_all(op.out);
      has_kept_inplace_store[(size_t)op.out] = 0;
      mark_range(op.in[0], op.idata[0], g.slots[(size_t)op.out].len);
      continue;
    }
    if (valid_strided_slice_read(op)) {
      if (!any_live(op.out) && !is_root[(size_t)op.out] &&
          !has_kept_inplace_store[(size_t)op.out]) {
        drop[k] = 1;
        ++removed;
        continue;
      }
      clear_all(op.out);
      has_kept_inplace_store[(size_t)op.out] = 0;
      mark_strided(op.in[0], op.idata[0], op.idata[1],
                   g.slots[(size_t)op.out].len);
      continue;
    }
    if (is_pure_dce_op(op) && !any_live(op.out) && !is_root[(size_t)op.out] &&
        !has_kept_inplace_store[(size_t)op.out]) {
      drop[k] = 1;
      ++removed;
      continue;
    }
    bool aliases_out = false;
    for (int j = 0; j < op.n_in; ++j)
      if (op.in[j] == op.out) aliases_out = true;
    if (op.out >= 0) {
      if (aliases_out) {
        has_kept_inplace_store[(size_t)op.out] = 1;
      } else {
        if (!is_root[(size_t)op.out]) clear_all(op.out);
        has_kept_inplace_store[(size_t)op.out] = 0;
      }
    }
    if (op.out2 >= 0) {
      if (!is_root[(size_t)op.out2]) clear_all(op.out2);
      has_kept_inplace_store[(size_t)op.out2] = 0;
    }
    for (int j = 0; j < op.n_in; ++j)
      if (op.in[j] >= 0) mark_all(op.in[j]);
  }

  if (removed) {
    std::vector<Op> kept;
    kept.reserve(n_ops - static_cast<size_t>(removed));
    for (size_t i = 0; i < n_ops; ++i)
      if (!drop[i]) kept.push_back(g.ops[i]);
    g.ops = std::move(kept);
  }
  return removed;
}

int elide_full_extent_stores(Graph& g, const std::vector<int>& roots) {
  if (debug_env("STANLI_NO_INPLACE")) return 0;

  std::unordered_set<int> root_set(roots.begin(), roots.end());
  if (g.result_slot >= 0) root_set.insert(g.result_slot);

  const size_t n_ops = g.ops.size();
  std::vector<std::vector<size_t>> readers(g.slots.size());
  std::vector<std::vector<size_t>> writers(g.slots.size());
  for (size_t i = 0; i < n_ops; ++i) {
    const Op& op = g.ops[i];
    for (int j = 0; j < op.n_in; ++j)
      if (op.in[j] >= 0) readers[(size_t)op.in[j]].push_back(i);
    if (op.out >= 0) writers[(size_t)op.out].push_back(i);
    if (op.out2 >= 0) writers[(size_t)op.out2].push_back(i);
  }

  const auto covers_destination = [&g](const Op& op) {
    const bool strided = op.opcode == OP_SET_SLICE_STRIDED ||
                         op.opcode == OP_SET_SLICE_STRIDED_INPLACE;
    if (op.opcode != OP_SET_SLICE && op.opcode != OP_SET_SLICE_INPLACE &&
        !strided)
      return false;
    return op.n_in == 2 && op.out >= 0 && op.in[1] >= 0 && op.n_idata >= 1 &&
           op.idata[0] == 0 && (!strided || op.idata[1] == 1) &&
           g.slots[(size_t)op.in[1]].len == g.slots[(size_t)op.out].len;
  };

  std::vector<char> drop(n_ops, 0);
  int removed = 0;
  for (size_t i = 0; i < n_ops; ++i) {
    const Op& op = g.ops[i];
    // A full-range slice is the same copy as a full-extent store. Keep
    // the single-reader source proof below: removing an identity copy with
    // shared adjoints can otherwise regroup floating-point additions.
    const bool identity_slice =
        op.opcode == OP_SLICE && op.n_in == 1 && op.in[0] >= 0 && op.out >= 0 &&
        op.out2 < 0 && op.variant == 0 && op.udata == nullptr &&
        !op.dyn_lengths && op.primal_source < 0 && op.n_idata == 1 &&
        op.idata != nullptr && op.idata[0] == 0 &&
        g.slots[(size_t)op.in[0]].len == g.slots[(size_t)op.out].len &&
        writers[(size_t)op.out].size() == 1;
    if (!identity_slice && !covers_destination(op)) continue;
    const int dest = op.out, val = op.in[identity_slice ? 0 : 1];
    if (dest == val) continue;
    if (root_set.count(dest) || root_set.count(val)) continue;
    if (g.slots[(size_t)dest].is_param || g.slots[(size_t)val].is_param)
      continue;
    // The destination's adjoints reach the value in one move today and one
    // per reader afterwards. Those sums agree to the bit only while the
    // value's own adjoint starts the region at zero, which a second reader
    // would break.
    const std::vector<size_t>& val_readers = readers[(size_t)val];
    if (val_readers.size() != 1 || val_readers[0] != i) continue;
    const std::vector<size_t>& val_writers = writers[(size_t)val];
    if (!val_writers.empty() && val_writers.back() >= i) continue;

    const std::vector<size_t>& dest_writers = writers[(size_t)dest];
    size_t next_write = n_ops;
    for (size_t w : dest_writers)
      if (w > i) {
        next_write = w;
        break;
      }
    // Whoever writes the destination next must neither read what this store
    // put there nor leave its adjoints for the reverse sweep to carry past
    // this point. A covering destructive store does neither: it only writes
    // forward, and it clears the range it owns in reverse.
    if (next_write < n_ops &&
        !((g.ops[next_write].opcode == OP_SET_SLICE_INPLACE ||
           g.ops[next_write].opcode == OP_SET_SLICE_STRIDED_INPLACE) &&
          g.ops[next_write].out == dest &&
          covers_destination(g.ops[next_write])))
      continue;

    std::vector<size_t> window;
    bool ok = true;
    for (size_t r : readers[(size_t)dest]) {
      if (r <= i || r >= next_write) continue;
      // Island bodies name outer slots in a payload this rename cannot
      // reach.
      if (g.ops[r].opcode == OP_ISLAND || g.ops[r].opcode == OP_LOOP ||
          g.ops[r].opcode == OP_REGION_MAP ||
          g.ops[r].opcode == OP_REDUCE_SUM) {
        ok = false;
        break;
      }
      window.push_back(r);
    }
    if (!ok) continue;

    for (size_t r : window) {
      Op& reader = g.ops[r];
      for (int j = 0; j < reader.n_in; ++j)
        if (reader.in[j] == dest) reader.in[j] = val;
    }
    drop[i] = 1;
    ++removed;
  }

  if (removed) {
    std::vector<Op> kept;
    kept.reserve(n_ops - (size_t)removed);
    for (size_t i = 0; i < n_ops; ++i)
      if (!drop[i]) kept.push_back(g.ops[i]);
    g.ops = std::move(kept);
  }
  return removed;
}

}  // namespace stanli
