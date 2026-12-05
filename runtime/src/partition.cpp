// Lane bucketing.
//
// Re-roll asks "does this template repeat with period P". That question
// cannot see a loop whose lanes are interleaved with anything else, and its
// period scan can arrive at a run mis-phased and never find the alignment
// (state_space_stochastic_level_stochastic_seasonal: one perfect four-op
// random walk that re-roll leaves entirely scalar because the window-sum loop
// before it left the scan off by two). This pass asks a different question:
// where does a lane END?
//
// A lane ends at a target term or at an element store, and reaches back as
// far as the ops whose values never leave it. Lane bounds are therefore
// computed, not discovered, and lanes need not be adjacent: they are grouped
// by a structural fingerprint (opcodes, shapes, dataflow edges, immediate
// SHAPES -- never which slot a lane reads, which is what lets two branches of
// a data condition share a bucket), and a bucket is rewritten in place of its
// first lane. A bucket whose lanes read different slots at one position
// splits into one bucket per slot.
//
// What a bucket's ops read is proven, not assumed: no slot the fused ops read
// from outside may be written while the run is in flight. That one rule
// carries three of the soundness obligations at once -- no cross-lane
// recurrence, no mid-bucket writer, and no destructive in-place store between
// the lanes -- because all three appear as a writer between the first lane's
// position and the last lane's end. Ops only ever move EARLIER, so an
// in-place store proven safe against a later reader stays safe, and a bucket
// that trips the rule splits at the writer rather than declining.
//
// One arm rewrites a whole chain rather than widening it. A lane that reads
// two scalars, multiplies them, subtracts a width-m vector, prepends a zero,
// cumulatively sums and hands the result to a scalar-outcome categorical is
// one row of a categorical_logit_glm_lpmf, because
// cumsum([0, ta - b_1, ...])[j] = j*t*a - sum_{i<=j} b_i. Buckets refine on
// the subtracted vector -- the item -- and the slope is whichever of the two
// scalars that refinement holds still.
#include <stanli/debug_switch.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/partition.hpp>

#include "pass_util.hpp"
#include "reroll_profile.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stanli {
namespace {

// The floor and the cost currencies are shared with reroll.cpp, which uses
// the same ones.
constexpr int64_t kMinLanes = detail::kMinLanes;
constexpr int64_t kOpCost = kLaneOpCost;
constexpr int64_t kPartitionMargin = kLanePartitionMargin;
constexpr int64_t kDensityElem = kLaneDensityElem;
// Splitting is bounded work, not a retry loop: each one costs a re-pass over
// a bucket, and a graph that presents thousands of interleaved writers must
// not turn that into a quadratic term.
constexpr int64_t kMaxSplits = 64;
constexpr int64_t kMaxSplitsPerBucket = 16;

// OP_CATEGORICAL is admitted only as a lane delimiter. Its complete per-call
// contract lives in the comparable variant byte, like the other registered
// densities.
bool is_blocked(const Op& op, bool is_delimiter) {
  if (op.opcode == OP_CATEGORICAL) return !is_delimiter || op.out2 >= 0;
  return is_effectful_op(op.opcode) || (op.opcode == OP_ADD && op.variant) ||
         has_op_trait(op.opcode, op_trait::kVariantGrouped) || op.out2 >= 0 ||
         op.udata != nullptr;
}

// Opcodes whose immediates are positions rather than values: two lanes
// reading different elements are the same computation over different data,
// which is exactly what a bucket resolves per input. Everything else keys on
// the values, as ops_match does.
bool idata_is_shape(uint16_t opcode) {
  return opcode == OP_INDEX || opcode == OP_SET_INDEX ||
         opcode == OP_SET_INDEX_INPLACE || opcode == OP_SLICE ||
         opcode == OP_SLICE_STRIDED ||
         has_op_trait(opcode, op_trait::kRerollIdataDensity);
}

// These carry their outcomes and trials as two IntGroups
// (density_layout.hpp). Everything else with kRerollIdataDensity carries one
// flat outcome array.
bool has_int_groups(uint16_t opcode) {
  return opcode == OP_BINOMIAL_LPMF || opcode == OP_BINOMIAL_LOGIT_LPMF ||
         opcode == OP_BETA_BINOMIAL_LPMF;
}

IntGroups binomial_groups(const Op& op) {
  return int_groups(op.idata, op.n_idata, 2);
}

bool elt_costs_per_element(uint16_t opcode) {
  return lane_elt_costs_per_element(opcode);
}

// Outcome elements per lane, or 0 when the immediates are not a layout this
// pass knows how to concatenate. Groups may be scalar or exactly W wide.
int64_t idata_width(const Op& op) {
  if (!has_op_trait(op.opcode, op_trait::kRerollIdataDensity)) return 1;
  if (outcome_idata_header(op.opcode)) return 0;
  if (!has_int_groups(op.opcode)) return op.n_idata;
  const IntGroups groups = binomial_groups(op);
  int64_t w = 1;
  for (int k = 0; k < groups.n; ++k) {
    const IntGroup& g = groups.group[k];
    if (g.scalar) continue;
    if (g.count < 1 || (w != 1 && w != g.count)) return 0;
    w = g.count;
  }
  return w;
}

struct Lane {
  size_t begin = 0;
  size_t end = 0;  // exclusive; end - 1 is the delimiter
};

enum class InKind { kInvariant, kConstLanes, kLaneLocal };

struct PosIn {
  InKind kind = InKind::kInvariant;
  int producer = -1;           // kLaneLocal: position within the lane
  std::vector<double> values;  // kConstLanes: one value per lane
  bool tile_wide = false;      // kInvariant/shared, len == width: OP_REP_MAT;
                               // a shared stored value: OP_REP_VEC
};

enum class Emit {
  kElide,        // reads the whole base in lane order: the base IS the value
  kSlice,        // one contiguous window
  kGather,       // arbitrary per-lane indices
  kShared,       // same value in every lane: emit the op once
  kRowSum,       // per-lane reduction of a width-W value
  kWiden,        // elementwise, one output element per lane per width
  kEltDensity,   // density consumed in-lane: variant bit 6, out[l] is lane l
  kTermDensity,  // every lane's out is a term: one summed density
  kTermWiden,    // every lane's out is a term: widen, then reduce
  kStore,        // the lane ends in an element store: one slice store
};

struct Pos {
  Emit emit = Emit::kShared;
  std::vector<PosIn> ins;
  std::vector<int> idx;  // kSlice/kStore: {start[, stride]}; kGather: indices
  int64_t width = 1;     // output elements per lane; ignored when kShared
  int64_t rows = 1;      // kEltDensity: outcome elements reduced back per lane
  bool shared = false;   // one value stands for every lane
  int out = -1;          // filled during emission
};

// The IRT chain, by position within the lane. `sub` holds the OP_SUB
// positions outermost first and `chain` every position the substitution
// consumes; anything else in the lane has to be dead.
struct Glm {
  uint8_t categorical_variant = 0;
  std::vector<int> chain;
  std::vector<int> sub;
  std::vector<int> held;  // each SUB's subtrahend producer, -1 when external
  int cat = -1, concat = -1, theta = -1, alpha = -1;
  int64_t m = 0;
};

}  // namespace

PartitionStats partition_lanes(Graph& g, Fills& fills,
                               std::vector<int>& target_terms,
                               const std::vector<int>& extra_roots,
                               bool fuse_shared_params) {
  PartitionStats st;
  if (debug_env("STANLI_NO_PARTITION")) return st;
  scale_repeated_terms(g, fills, target_terms);
  const size_t n_ops = g.ops.size();
  if (n_ops < 2 * (size_t)kMinLanes) return st;

  std::unordered_set<int> term_set(target_terms.begin(), target_terms.end());
  std::unordered_set<int> root_set(extra_roots.begin(), extra_roots.end());
  if (g.result_slot >= 0) root_set.insert(g.result_slot);

  // Most graphs have too few lane ends to hold a bucket at all. Answer that
  // in one scan, before allocating anything per slot.
  int64_t delimiters = 0;
  for (const Op& op : g.ops) {
    ++st.segment_steps;
    if ((op.out >= 0 && term_set.count(op.out) != 0) || is_element_store(op))
      ++delimiters;
  }
  if (delimiters < kMinLanes) return st;

  const size_t n_slots = g.slots.size();
  std::vector<std::vector<size_t>> uses(n_slots);
  std::vector<std::vector<size_t>> writers(n_slots);
  for (size_t u = 0; u < n_ops; ++u) {
    const Op& op = g.ops[u];
    for (int j = 0; j < op.n_in; ++j)
      if (op.in[j] >= 0) uses[(size_t)op.in[j]].push_back(u);
    if (op.out >= 0) writers[(size_t)op.out].push_back(u);
    if (op.out2 >= 0) writers[(size_t)op.out2].push_back(u);
  }

  // Both lists are built by walking u upwards, so both are sorted and every
  // question below is a range question. Answering those by scanning is what
  // made re-roll quadratic in time on ldaK5; binary search reads only the
  // entries that can matter, and every entry read is counted so the scaling
  // test can assert on an exact integer.
  // The first entry in [lo, hi) that is not one of `mine`, else n_ops.
  const auto first_in_range_but = [&](const std::vector<size_t>& v, size_t lo,
                                      size_t hi,
                                      const std::unordered_set<size_t>& mine) {
    for (auto it = first_at_or_after(v, lo, st.list_steps);
         it != v.end() && *it < hi; ++it) {
      ++st.list_steps;
      if (mine.count(*it) == 0) return *it;
    }
    return n_ops;
  };

  // ---- segmentation ---------------------------------------------------
  std::vector<Lane> lanes;
  size_t run_begin = 0;
  for (size_t u = 0; u < n_ops; ++u) {
    ++st.segment_steps;
    const Op& op = g.ops[u];
    // A slot the executor reads out of the arena, or a second output, ends
    // the run without opening a lane: those values must still be written
    // where they are.
    if (op.out2 >= 0 || (op.out >= 0 && root_set.count(op.out) != 0)) {
      run_begin = u + 1;
      continue;
    }
    const bool term_delim = op.out >= 0 && term_set.count(op.out) != 0 &&
                            uses[(size_t)op.out].empty() &&
                            writers[(size_t)op.out].size() == 1;
    if (!term_delim && !is_element_store(op)) continue;
    // Reach back over the ops whose values never leave the lane. An op that
    // is read later is not part of any lane: it stays where it is, and the
    // lane starts after it. Nor is an op nothing reads, such as an inlined
    // argument a branch did not use: it would decide the bucket.
    size_t begin = u;
    while (begin > run_begin) {
      ++st.segment_steps;
      const Op& prev = g.ops[begin - 1];
      const int o = prev.out;
      if (o < 0 || prev.out2 >= 0 || g.slots[(size_t)o].is_param ||
          term_set.count(o) != 0 || root_set.count(o) != 0 ||
          writers[(size_t)o].size() != 1 || uses[(size_t)o].empty() ||
          any_at_or_after(uses[(size_t)o], u + 1, st.list_steps))
        break;
      --begin;
    }
    lanes.push_back(Lane{begin, u + 1});
    run_begin = u + 1;
  }
  if ((int64_t)lanes.size() < kMinLanes) return st;

  // ---- fingerprint and bucket -----------------------------------------
  std::unordered_map<Key, int, KeyHash> bucket_of;
  std::vector<std::vector<int>> buckets;  // in first-lane order
  Key key;
  std::unordered_map<int, int> pos_of;
  for (size_t li = 0; li < lanes.size(); ++li) {
    const Lane& lane = lanes[li];
    key.w.assign(1, (int64_t)(lane.end - lane.begin));
    pos_of.clear();
    bool ok = true;
    for (size_t u = lane.begin; u < lane.end && ok; ++u) {
      ++st.fingerprint_steps;
      const Op& op = g.ops[u];
      if (is_blocked(op, u + 1 == lane.end)) {
        ok = false;
        break;
      }
      key.w.push_back(op.opcode);
      key.w.push_back(op.variant);
      key.w.push_back(op.n_in);
      key.w.push_back(g.slots[(size_t)op.out].len);
      key.w.push_back(term_set.count(op.out) != 0);
      for (int j = 0; j < op.n_in; ++j) {
        const int s = op.in[j];
        key.w.push_back(s >= 0 ? g.slots[(size_t)s].len : -1);
        const auto it = pos_of.find(s);
        key.w.push_back(it == pos_of.end() ? -1 : it->second);
      }
      key.w.push_back(op.n_idata);
      if (!idata_is_shape(op.opcode)) {
        for (int64_t m = 0; m < op.n_idata; ++m) key.w.push_back(op.idata[m]);
      } else if (has_int_groups(op.opcode)) {
        // The group widths, not their values: a scalar group and a vector
        // group concatenate differently and must not share a bucket.
        const IntGroups groups = binomial_groups(op);
        for (int k = 0; k < groups.n; ++k) {
          key.w.push_back(groups.group[k].count);
          key.w.push_back(groups.group[k].scalar);
        }
      }
      pos_of[op.out] = (int)(u - lane.begin);
    }
    if (!ok) continue;
    const auto ins = bucket_of.emplace(key, (int)buckets.size());
    if (ins.second) buckets.emplace_back();
    buckets[(size_t)ins.first->second].push_back((int)li);
  }

  const std::unordered_map<int, double> const_val = scalar_constants(fills);
  // Effects that a fused lane must not move ahead of: effectful ops, and any
  // op whose payload may hold one, unless it is a region proven free of
  // effects. The effectful densities are left out: their argument errors
  // reorder like those of any other density, which every fused bucket
  // already moves.
  const auto is_barrier = [](const Op& op) {
    if (op.opcode == OP_CATEGORICAL || op.opcode == OP_ALL_INTEGER_DENSITY)
      return false;
    if (is_effectful_op(op.opcode)) return true;
    if (op.udata == nullptr) return false;
    return op.opcode != OP_ISLAND ||
           island_has_effect(*static_cast<const IslandProg*>(op.udata));
  };
  std::vector<size_t> effects;
  for (size_t u = 0; u < n_ops; ++u)
    if (is_barrier(g.ops[u])) effects.push_back(u);

  std::vector<char> dropped(n_ops, 0);
  std::vector<int> emit_at(n_ops, -1);
  std::vector<std::vector<Op>> emitted;

  const auto attach_idata = [&](Op& o, std::vector<int> v) {
    g.idata_pool.push_back(std::move(v));
    o.idata = g.idata_pool.back().data();
    o.n_idata = (int64_t)g.idata_pool.back().size();
  };
  TermRetirement retired;

  // Everything an item's chain reads from outside has to hold still from its
  // first lane to its last, which is the proof the buckets below also make.
  const auto op_of = [&](int lane_id, int p) -> const Op& {
    return g.ops[lanes[(size_t)lane_id].begin + (size_t)p];
  };
  const auto emit_glm_item = [&](const std::vector<int>& ids, const Glm& glm,
                                 int x_at, int a_at) {
    const int64_t n = (int64_t)ids.size();
    const auto at = [&](int p, int64_t l) -> const Op& {
      return op_of(ids[(size_t)l], p);
    };
    const size_t lo = lanes[(size_t)ids[0]].begin;
    const size_t hi = lanes[(size_t)ids[(size_t)(n - 1)]].end;
    const auto settled = [&](int s) {
      if (s < 0 || (size_t)s >= n_slots) return false;
      const auto it = first_at_or_after(writers[(size_t)s], lo, st.list_steps);
      return it == writers[(size_t)s].end() || *it >= hi;
    };

    const int x_base = at(x_at, 0).in[0];
    const int64_t x_len = g.slots[(size_t)x_base].len;
    std::vector<int> rows;
    rows.reserve((size_t)(n + 2));
    for (int64_t l = 0; l < n; ++l) {
      const int idx = at(x_at, l).idata[0];
      if (idx < 0 || idx >= x_len) return false;
      rows.push_back(idx);
    }
    if (!settled(x_base) || !settled(at(a_at, 0).in[0])) return false;

    // The outcome is a 1-based category, and the GLM reads it as an integer
    // out of its own immediates rather than off a slot.
    std::vector<int> outcomes;
    outcomes.reserve((size_t)(n + 2));
    for (int64_t l = 0; l < n; ++l) {
      const auto y = const_val.find(at(glm.cat, l).in[0]);
      if (y == const_val.end() ||
          !writers[(size_t)at(glm.cat, l).in[0]].empty())
        return false;
      if (!(y->second >= 1.0 && y->second <= (double)(glm.m + 1))) return false;
      const int c = (int)y->second;
      if ((double)c != y->second) return false;
      outcomes.push_back(c);
    }

    std::vector<Op> out_ops;
    const auto add = [&](uint16_t opcode, std::initializer_list<int> ins,
                         int64_t len) {
      Op o;
      o.opcode = opcode;
      o.n_in = 0;
      for (int s : ins) o.in[o.n_in++] = s;
      o.out = g.add_slot(len, false);
      out_ops.push_back(o);
      return o.out;
    };
    const auto carry = [&](int p, int64_t len) {
      Op o = at(p, 0);
      o.out = g.add_slot(len, false);
      out_ops.push_back(o);
      return o.out;
    };

    // The thresholds this item subtracts, summed: the chain takes them off
    // one at a time and cumsum is linear, so their sum is the segment.
    int seg = -1;
    for (size_t j = 0; j < glm.sub.size(); ++j) {
      const int q = glm.held[j];
      const int held = at(glm.sub[j], 0).in[1];
      int s = held;
      if (q >= 0) {
        if (!settled(at(q, 0).in[0])) return false;
        s = carry(q, g.slots[(size_t)held].len);
      } else if (!settled(held)) {
        return false;
      }
      if (seg < 0)
        seg = s;
      else if (g.slots[(size_t)s].len > g.slots[(size_t)seg].len)
        seg = add(OP_ADD, {s, seg}, g.slots[(size_t)s].len);
      else
        seg = add(OP_ADD, {seg, s}, g.slots[(size_t)seg].len);
    }
    if (g.slots[(size_t)seg].len != glm.m) return false;

    Op gather;
    gather.opcode = OP_GATHER;
    gather.n_in = 1;
    gather.in[0] = x_base;
    gather.out = g.add_slot(n, false);
    attach_idata(gather, rows);
    out_ops.push_back(gather);

    const int slope = g.add_slot(glm.m + 1, false);
    std::vector<double> steps((size_t)(glm.m + 1));
    for (int64_t j = 0; j <= glm.m; ++j) steps[(size_t)j] = (double)j;
    fills.emplace_back(slope, std::move(steps));
    const int zero = g.add_slot(1, false);
    fills.emplace_back(zero, std::vector<double>{0.0});

    const int beta = add(OP_MUL, {slope, carry(a_at, 1)}, glm.m + 1);
    const int cs = add(OP_CUMSUM, {seg}, glm.m);
    const int alpha =
        add(OP_CONCAT2, {zero, add(OP_NEG, {cs}, glm.m)}, glm.m + 1);

    Op lp;
    lp.opcode = OP_CATEGORICAL_LOGIT_GLM_LPMF;
    lp.n_in = 3;
    lp.in[0] = gather.out;
    lp.in[1] = alpha;
    lp.in[2] = beta;
    lp.out = g.add_slot(1, false);
    lp.variant =
        DensityMode{0x7u, false,
                    (glm.categorical_variant & kCategoricalPropto) != 0}
            .byte();
    append_glm_layout(outcomes, (int)n, 1, 0);
    attach_idata(lp, std::move(outcomes));
    out_ops.push_back(lp);

    std::vector<int> dead;
    for (int64_t l = 0; l < n; ++l) {
      dead.push_back(at(glm.cat, l).out);
      for (size_t u = lanes[(size_t)ids[(size_t)l]].begin;
           u < lanes[(size_t)ids[(size_t)l]].end; ++u)
        dropped[u] = 1;
    }
    retired.retire(dead, lp.out, term_set);
    emit_at[lo] = (int)emitted.size();
    emitted.push_back(std::move(out_ops));
    ++st.groups;
    st.lanes += (int)n;
    return true;
  };

  // Persons are deliberately not part of the item key: they are what the
  // design matrix gathers, repeats and all.
  const auto emit_glm = [&](const std::vector<int>& ids, const Glm& glm) {
    std::unordered_map<Key, int, KeyHash> item_of;
    std::vector<std::vector<int>> items;
    Key key;
    for (int id : ids) {
      key.w.clear();
      for (size_t j = 0; j < glm.sub.size(); ++j) {
        const int q = glm.held[j];
        const int held = op_of(id, glm.sub[j]).in[1];
        key.w.push_back(q >= 0 ? op_of(id, q).in[0] : held);
        key.w.push_back(q >= 0 ? op_of(id, q).idata[0] : -1);
        key.w.push_back(g.slots[(size_t)held].len);
      }
      const auto ins = item_of.emplace(key, (int)items.size());
      if (ins.second) items.emplace_back();
      items[(size_t)ins.first->second].push_back(id);
    }
    bool any = false;
    for (const std::vector<int>& grp : items) {
      if ((int64_t)grp.size() < kMinLanes) continue;
      const auto held_still = [&](int p) {
        for (size_t l = 1; l < grp.size(); ++l)
          if (op_of(grp[l], p).in[0] != op_of(grp[0], p).in[0] ||
              op_of(grp[l], p).idata[0] != op_of(grp[0], p).idata[0])
            return false;
        return true;
      };
      const bool a = held_still(glm.theta), b = held_still(glm.alpha);
      if (a == b) continue;  // the slope is whichever one the item pins
      const int a_at = a ? glm.theta : glm.alpha;
      const int x_at = a ? glm.alpha : glm.theta;
      bool one_base = true;
      for (size_t l = 1; l < grp.size(); ++l)
        one_base =
            one_base && op_of(grp[l], x_at).in[0] == op_of(grp[0], x_at).in[0];
      any = (one_base && emit_glm_item(grp, glm, x_at, a_at)) || any;
    }
    return any;
  };

  // A worklist rather than a loop: a bucket whose base is written between two
  // of its lanes splits at that op and both halves are reconsidered, so an
  // interleaved model still gets the lanes on either side. Splits are capped
  // for the reason the per-period arrays in reroll.cpp are.
  struct WorkBucket {
    size_t root;
    std::vector<int> ids;
  };
  std::vector<WorkBucket> work;
  work.reserve(buckets.size());
  for (size_t b = 0; b < buckets.size(); ++b)
    work.push_back(WorkBucket{b, std::move(buckets[b])});
  std::vector<int64_t> bucket_splits(buckets.size(), 0);
  int64_t splits = 0;
  for (size_t bi = 0; bi < work.size(); ++bi) {
    const size_t root = work[bi].root;
    const std::vector<int> ids = work[bi].ids;
    const int64_t L = (int64_t)ids.size();
    if (L < kMinLanes) continue;
    const Lane& lane0 = lanes[(size_t)ids[0]];
    const int k = (int)(lane0.end - lane0.begin);
    const size_t first_begin = lane0.begin;
    const auto op_at = [&](int p, int64_t l) -> const Op& {
      return g.ops[lanes[(size_t)ids[(size_t)l]].begin + (size_t)p];
    };
    // Split at the op that broke the run and requeue the halves. A lane
    // straddling it belongs to neither.
    size_t split_at = n_ops;
    std::optional<LaneDeclineRecord> why;
    const auto decline = [&](LaneDecline reason, uint16_t opcode) {
      if (!why)
        why = LaneDeclineRecord{reason, (int64_t)lane0.begin, L, 0, opcode};
    };
    const auto split_here = [&]() {
      if (split_at >= n_ops) return false;
      if (splits >= kMaxSplits || bucket_splits[root] >= kMaxSplitsPerBucket) {
        why->why = LaneDecline::kSplitCap;
        return false;
      }
      std::vector<int> lo, hi;
      for (int id : ids) {
        if (lanes[(size_t)id].end <= split_at)
          lo.push_back(id);
        else if (lanes[(size_t)id].begin > split_at)
          hi.push_back(id);
      }
      if (lo.size() == ids.size() || hi.size() == ids.size()) return false;
      ++splits;
      ++bucket_splits[root];
      if ((int64_t)lo.size() >= kMinLanes)
        work.push_back(WorkBucket{root, std::move(lo)});
      if ((int64_t)hi.size() >= kMinLanes)
        work.push_back(WorkBucket{root, std::move(hi)});
      return true;
    };
    // Lanes that read different slots at one position may still fuse in
    // groups that each read one slot there, as two branches of a data
    // condition do. Constants form one group, since they fuse as values.
    int vary_p = -1, vary_j = -1;
    const auto split_by_slot = [&]() {
      if (splits >= kMaxSplits || bucket_splits[root] >= kMaxSplitsPerBucket) {
        why->why = LaneDecline::kSplitCap;
        return false;
      }
      std::unordered_map<int, size_t> group_of;
      std::vector<std::vector<int>> groups;
      for (int64_t l = 0; l < L; ++l) {
        const int s = op_at(vary_p, l).in[vary_j];
        const bool constant =
            const_val.count(s) != 0 && writers[(size_t)s].empty();
        const auto it = group_of.emplace(constant ? -1 : s, groups.size());
        if (it.second) groups.emplace_back();
        groups[it.first->second].push_back(ids[(size_t)l]);
      }
      bool any = false;
      for (std::vector<int>& grp : groups)
        if ((int64_t)grp.size() >= kMinLanes) {
          work.push_back(WorkBucket{root, std::move(grp)});
          any = true;
        }
      if (any) {
        ++splits;
        ++bucket_splits[root];
      }
      return any;
    };
    // Every slot the fused ops read from outside the bucket must hold still
    // for the length of the run: a writer between the lanes is a cross-lane
    // recurrence, a mid-bucket store, or a destructive update, and the fused
    // read happens at the first lane's position.
    const size_t last_end = lanes[(size_t)ids[(size_t)(L - 1)]].end;
    const auto settled = [&](int s) {
      if (s < 0 || (size_t)s >= n_slots) return false;
      const auto it =
          first_at_or_after(writers[(size_t)s], first_begin, st.list_steps);
      if (it == writers[(size_t)s].end() || *it >= last_end) return true;
      split_at = std::min(split_at, *it);
      return false;
    };
    // A store-delimited bucket owns its base: the base is the one slot the
    // lanes write, so its proof runs against the whole run instead.
    const bool store_delim = is_element_store(op_at(k - 1, 0));
    std::unordered_set<size_t> delim_at;
    if (store_delim)
      for (int64_t l = 0; l < L; ++l)
        delim_at.insert(lanes[(size_t)ids[(size_t)l]].end - 1);

    // The fused ops run at the first lane's position, so an effect between
    // the lanes (a print, a reject, an argument check) would run after work
    // that used to follow it. Split there.
    bool effect_between = false;
    size_t lane_at = 0;
    for (auto it = first_at_or_after(effects, first_begin, st.list_steps);
         it != effects.end() && *it < last_end; ++it) {
      ++st.list_steps;
      while (lanes[(size_t)ids[lane_at]].end <= *it) ++lane_at;
      if (lanes[(size_t)ids[lane_at]].begin <= *it) continue;  // in a lane
      split_at = *it;
      decline(LaneDecline::kEffectBetween, g.ops[*it].opcode);
      effect_between = true;
      break;
    }
    if (effect_between) {
      if (!split_here()) st.declines.push_back(*why);
      continue;
    }

    pos_of.clear();
    for (int p = 0; p < k; ++p) pos_of[op_at(p, 0).out] = p;
    const auto local_at = [&](int slot, int before) {
      const auto it = pos_of.find(slot);
      return it != pos_of.end() && it->second < before ? it->second : -1;
    };

    // ---- GLM synthesis --------------------------------------------------
    Glm glm;
    if (op_at(k - 1, 0).opcode == OP_CATEGORICAL) {
      const Op& cat = op_at(k - 1, 0);
      glm.categorical_variant = cat.variant;
      int at = local_at(cat.in[1], k - 1);
      bool hit = (cat.variant & kCategoricalScalarOutcome) &&
                 (cat.variant & kCategoricalArgAutodiff) &&
                 g.slots[(size_t)cat.in[0]].len == 1 &&
                 local_at(cat.in[0], k - 1) < 0 && at >= 0;
      glm.chain.push_back(k - 1);
      const auto step = [&](uint16_t opcode) {
        if (!hit) return;
        const Op& o = op_at(at, 0);
        glm.chain.push_back(at);
        hit = o.opcode == opcode && o.n_in == 1 && o.n_idata == 0 &&
              (at = local_at(o.in[0], at)) >= 0;
      };
      if (hit && !(cat.variant & kCategoricalLogit)) step(OP_SOFTMAX);
      step(OP_CUMSUM);
      if (hit) {
        const Op& cc = op_at(at, 0);
        glm.chain.push_back(at);
        glm.concat = at;
        const auto zero = const_val.find(cc.n_in == 2 ? cc.in[0] : -1);
        hit = cc.opcode == OP_CONCAT2 && zero != const_val.end() &&
              zero->second == 0.0 && writers[(size_t)cc.in[0]].empty() &&
              (at = local_at(cc.in[1], at)) >= 0;
      }
      // The subtrahends peel off outermost first; what is left is the
      // product. Their sum is the segment whose cumsum the intercepts are.
      while (hit && op_at(at, 0).n_in == 2 && op_at(at, 0).opcode == OP_SUB &&
             glm.sub.size() < 2) {
        glm.sub.push_back(at);
        glm.chain.push_back(at);
        const int held = local_at(op_at(at, 0).in[1], at);
        glm.held.push_back(held);
        if (held >= 0) {
          const Op& o = op_at(held, 0);
          glm.chain.push_back(held);
          hit = (o.opcode == OP_INDEX || o.opcode == OP_SLICE) && o.n_in == 1 &&
                o.n_idata == 1 && local_at(o.in[0], held) < 0;
        }
        at = local_at(op_at(at, 0).in[0], at);
        hit = hit && at >= 0;
      }
      if (hit && !glm.sub.empty()) {
        const Op& mul = op_at(at, 0);
        glm.chain.push_back(at);
        glm.m = g.slots[(size_t)op_at(glm.sub[0], 0).out].len;
        hit = mul.opcode == OP_MUL && mul.n_in == 2 &&
              g.slots[(size_t)mul.out].len == 1 && glm.m > 0 &&
              g.slots[(size_t)op_at(glm.concat, 0).out].len == glm.m + 1 &&
              (glm.theta = local_at(mul.in[0], at)) >= 0 &&
              (glm.alpha = local_at(mul.in[1], at)) >= 0 &&
              glm.theta != glm.alpha;
      } else {
        hit = false;
      }
      for (int p : {glm.theta, glm.alpha}) {
        if (!hit) break;
        const Op& o = op_at(p, 0);
        glm.chain.push_back(p);
        hit = o.opcode == OP_INDEX && o.n_in == 1 && o.n_idata == 1 &&
              g.slots[(size_t)o.out].len == 1 && local_at(o.in[0], p) < 0;
      }
      // Everything the substitution does not consume has to be dead: gpcm
      // emits the same threshold slice three times per lane and reads one.
      for (int p = 0; hit && p < k; ++p)
        hit = std::find(glm.chain.begin(), glm.chain.end(), p) !=
                  glm.chain.end() ||
              uses[(size_t)op_at(p, 0).out].empty();
      if (hit) glm.cat = k - 1;
    }
    if (glm.cat >= 0 && emit_glm(ids, glm)) continue;

    std::vector<Pos> pos((size_t)k);
    bool ok = true;
    for (int p = 0; p < k && ok; ++p) {
      const Op& t = op_at(p, 0);
      Pos& ap = pos[(size_t)p];
      ap.ins.resize((size_t)t.n_in);
      const bool is_term = term_set.count(t.out) != 0;
      bool all_shared = true;  // this op computes one value for every lane
      int64_t width = 0;       // per-lane elements of the varying inputs
      // A shared or invariant input the kernels cannot broadcast (len != 1):
      // a candidate to tile via OP_REP_MAT once `width` is known, resolved
      // after this loop and after the all-shared hoist below, so a fully
      // shared position still hoists first regardless of its width.
      std::vector<int> wide_candidates;

      for (int j = 0; j < t.n_in && ok; ++j) {
        PosIn& in = ap.ins[(size_t)j];
        const auto local = pos_of.find(t.in[j]);
        if (local != pos_of.end() && local->second < p) {
          in.kind = InKind::kLaneLocal;
          in.producer = local->second;
          const Pos& prod = pos[(size_t)local->second];
          if (prod.shared) {
            if (g.slots[(size_t)t.in[j]].len != 1) wide_candidates.push_back(j);
          } else {
            all_shared = false;
            if (width && width != prod.width) {
              ok = false;
              decline(LaneDecline::kWidth, t.opcode);
            }
            width = prod.width;
          }
          continue;
        }
        bool invariant = true;
        for (int64_t l = 1; l < L && invariant; ++l)
          invariant = op_at(p, l).in[j] == t.in[j];
        if (invariant) {
          in.kind = InKind::kInvariant;
          if (store_delim && p == k - 1 && j == 0) continue;
          if (!settled(t.in[j])) {
            ok = false;
            decline(LaneDecline::kWrittenBetween, t.opcode);
          }
          if (t.in[j] >= 0 && g.slots[(size_t)t.in[j]].len != 1)
            wide_candidates.push_back(j);
          continue;
        }
        std::vector<double> vals;
        vals.reserve((size_t)L);
        for (int64_t l = 0; l < L; ++l) {
          const int s = op_at(p, l).in[j];
          const auto cit = const_val.find(s);
          if (cit == const_val.end() || !writers[(size_t)s].empty()) break;
          vals.push_back(cit->second);
        }
        if ((int64_t)vals.size() != L) {
          ok = false;  // a different slot per lane that is not a constant
          decline(LaneDecline::kVaryingSlot, t.opcode);
          vary_p = p;
          vary_j = j;
          break;
        }
        in.kind = InKind::kConstLanes;
        in.values = std::move(vals);
        all_shared = false;
        // A categorical's outcome is one per lane whatever its row's width.
        if (t.opcode == OP_CATEGORICAL && j == 0) continue;
        if (width && width != 1) {
          ok = false;
          decline(LaneDecline::kWidth, t.opcode);
        }
        width = 1;
      }
      if (!ok) break;
      if (width == 0) width = 1;

      bool idata_shared = true;
      for (int64_t l = 1; l < L && idata_shared; ++l)
        for (int64_t m = 0; m < t.n_idata; ++m)
          if (op_at(p, l).idata[m] != t.idata[m]) {
            idata_shared = false;
            break;
          }

      // Indexed reads of a base the whole bucket shares. These are the only
      // positions whose immediates may differ across lanes without the op
      // itself being lane-varying work.
      const bool strided_read = t.opcode == OP_SLICE_STRIDED && t.n_idata == 2;
      const bool indexed_read =
          ((t.opcode == OP_INDEX || t.opcode == OP_SLICE) && t.n_idata == 1) ||
          strided_read;
      if (indexed_read && t.n_in == 1 && !is_term &&
          ap.ins[0].kind == InKind::kInvariant && !idata_shared) {
        const int64_t blen = g.slots[(size_t)t.in[0]].len;
        const int64_t w = g.slots[(size_t)t.out].len;
        const int64_t step = strided_read ? t.idata[1] : 1;
        ap.width = w;
        ap.idx.reserve((size_t)(L * w));
        for (int64_t l = 0; l < L; ++l) {
          const Op& o = op_at(p, l);
          const int64_t start = o.idata[0];
          if (start < 0 || step < 1 || start + (w - 1) * step >= blen ||
              (strided_read && o.idata[1] != step)) {
            ok = false;
            decline(LaneDecline::kIndexShape, t.opcode);
            break;
          }
          for (int64_t e = 0; e < w; ++e)
            ap.idx.push_back((int)(start + e * step));
        }
        if (!ok) break;
        // Every lane's window, concatenated in lane order: one contiguous
        // run (any width, not only w==1) is a slice, or the whole base for
        // free; anything else is a gather, which is always correct here
        // since these came from `ap.idx` regardless of source stride.
        std::vector<int64_t> flat(ap.idx.begin(), ap.idx.end());
        const FlatOffsetRun run = classify_flat_offsets(flat);
        if (run.kind == BuiltinSliceMap::Kind::Contiguous && run.offset == 0 &&
            (int64_t)ap.idx.size() == blen) {
          ap.emit = Emit::kElide;
        } else if (run.kind == BuiltinSliceMap::Kind::Contiguous) {
          ap.emit = Emit::kSlice;
          ap.idx.assign(1, (int)run.offset);
        } else {
          ap.emit = Emit::kGather;
        }
        continue;
      }

      // The lane ends by writing one element of a vector nothing else reads
      // while the run is in flight (Survey_model's lp_parts accumulator).
      // Indices that march by a constant stride become one slice store.
      if (store_delim && p == k - 1) {
        const int vec = t.in[0];
        const int64_t blen = g.slots[(size_t)vec].len;
        const int64_t start = t.idata[0];
        const int64_t step = L >= 2 ? (int64_t)op_at(p, 1).idata[0] - start : 1;
        ok = ap.ins[0].kind == InKind::kInvariant &&
             (ap.ins[1].kind == InKind::kLaneLocal ||
              ap.ins[1].kind == InKind::kConstLanes) &&
             width == 1 && step >= 1 && start >= 0 &&
             start + (L - 1) * step < blen && root_set.count(vec) == 0 &&
             term_set.count(vec) == 0;
        for (int64_t l = 1; l < L && ok; ++l)
          ok = op_at(p, l).idata[0] == start + l * step;
        // The whole run moves to the first lane's position, so nothing may
        // read the vector half-written, and a writer after it would need the
        // tail renaming this pass deliberately does not do.
        if (ok) {
          const size_t reader = first_in_range_but(
              uses[(size_t)vec], first_begin, last_end, delim_at);
          const size_t other = first_in_range_but(
              writers[(size_t)vec], first_begin, last_end, delim_at);
          if (reader < n_ops || other < n_ops) {
            split_at = std::min(split_at, std::min(reader, other));
            ok = false;
          } else if (any_at_or_after(writers[(size_t)vec], last_end,
                                     st.list_steps)) {
            ok = false;
          }
        }
        if (!ok) {
          decline(LaneDecline::kStoreShape, t.opcode);
          break;
        }
        // A value that hoisted to one scalar (exp(a) in every row) is
        // broadcast to the L elements the store writes (#690).
        ap.ins[1].tile_wide = ap.ins[1].kind == InKind::kLaneLocal &&
                              pos[(size_t)ap.ins[1].producer].shared;
        ap.emit = Emit::kStore;
        ap.width = 1;
        ap.idx.assign(1, (int)start);
        if (step != 1) ap.idx.push_back((int)step);
        continue;
      }

      if (all_shared && idata_shared && !is_term) {
        ap.emit = Emit::kShared;
        ap.shared = true;
        continue;
      }
      // A wide candidate that matches the position's own width tiles via
      // OP_REP_MAT (mode chosen by the fused vector's packing order at
      // emission); anything else is a width the kernels cannot broadcast
      // and cannot pack.
      bool wide_shared = false;
      for (int j : wide_candidates) {
        if (g.slots[(size_t)t.in[j]].len == width)
          ap.ins[(size_t)j].tile_wide = true;
        else
          wide_shared = true;
      }
      if (wide_shared) {
        ok = false;
        decline(LaneDecline::kWidth, t.opcode);
        break;
      }
      // L lanes computing the identical scalar, each one a term: the const
      // pool dedup'd even the data argument. One fused op would compute one
      // lane's value where the target owes L of them. An integer-outcome
      // density is the exception that proves it: concatenating the lanes'
      // immediates is itself the widening, so its fused form does compute L.
      if (is_term && all_shared &&
          !has_op_trait(t.opcode, op_trait::kRerollIdataDensity)) {
        ok = false;
        decline(LaneDecline::kIdenticalLanes, t.opcode);
        break;
      }
      ap.width = width;

      if (t.opcode == OP_SUM_VEC && t.n_in == 1 && !is_term &&
          ap.ins[0].kind == InKind::kLaneLocal && width >= 2) {
        ap.emit = Emit::kRowSum;
        ap.width = 1;
        continue;
      }
      // One scalar-outcome categorical per lane, each over its own row: the
      // fused op takes the lanes' outcomes and their rows end to end.
      if (t.opcode == OP_CATEGORICAL) {
        constexpr uint8_t kScalar =
            kCategoricalScalarOutcome | kCategoricalArgAutodiff;
        ok = is_term && (t.variant & kScalar) == kScalar &&
             !(t.variant & kCategoricalRows) &&
             ap.ins[0].kind == InKind::kConstLanes &&
             ap.ins[1].kind == InKind::kLaneLocal &&
             !pos[(size_t)ap.ins[1].producer].shared &&
             width == g.slots[(size_t)t.in[1]].len;
        if (!ok) {
          decline(LaneDecline::kDensityForm, t.opcode);
          break;
        }
        ap.width = 1;
        ap.rows = width;
        ap.emit = Emit::kTermDensity;
        continue;
      }
      if (has_op_trait(t.opcode, op_trait::kRerollAnyDensity)) {
        // A width-W outcome group is W lps per lane: the real arguments are
        // W wide too, and a lane that consumes its density rather than
        // ending at it needs them summed back per lane.
        const int64_t dw = idata_width(t);
        const int64_t w = all_shared ? dw : width;
        if (dw < 1 || (dw != 1 && dw != w)) {
          ok = false;
          decline(LaneDecline::kDensityForm, t.opcode);
          break;
        }
        ap.width = 1;
        ap.rows = w;
        ap.emit = is_term ? Emit::kTermDensity : Emit::kEltDensity;
        continue;
      }
      if (has_op_trait(t.opcode, op_trait::kRerollWidenable)) {
        if (is_term && width != 1) {
          ok = false;
          decline(LaneDecline::kWidth, t.opcode);
          break;
        }
        ap.emit = is_term ? Emit::kTermWiden : Emit::kWiden;
        continue;
      }
      ok = false;
      decline(LaneDecline::kOpcode, t.opcode);
    }
    if (!ok) {
      const bool requeued = vary_p >= 0 ? split_by_slot() : split_here();
      if (!requeued) st.declines.push_back(*why);
      continue;
    }
    // Preserve per-lane reverse order when several operations contribute to
    // the same active scalar. Grouping all contributions by opcode can lose
    // many ULP even though every individual kernel is exact.
    std::unordered_set<int> shared_adjoints;
    for (int p = 0; p < k && ok && !fuse_shared_params; ++p) {
      const Op& op = op_at(p, 0);
      const bool hoisted = pos[(size_t)p].emit == Emit::kShared;
      std::unordered_set<int> in_op;
      for (int j = 0; j < op.n_in && ok; ++j) {
        const int s = op.in[j];
        if (pos[(size_t)p].ins[j].kind != InKind::kInvariant || s < 0 ||
            reads_without_adjoint(op, j) || g.slots[(size_t)s].len != 1 ||
            (!g.slots[(size_t)s].is_param && writers[(size_t)s].empty()))
          continue;
        if (hoisted ? !in_op.insert(s).second
                    : !shared_adjoints.insert(s).second) {
          ok = false;
          decline(LaneDecline::kSharedAdjoint, op.opcode);
        }
      }
    }
    if (!ok) {
      ++st.declined;
      st.declines.push_back(*why);
      continue;
    }
    // Exactly one delimiter per lane, at its end: any other disposition
    // would leave the term list -- or the vector the lane stores into --
    // describing work that no longer happens.
    for (int p = 0; p < k && ok; ++p) {
      const Emit e = pos[(size_t)p].emit;
      const bool delim =
          e == Emit::kTermDensity || e == Emit::kTermWiden || e == Emit::kStore;
      ok = delim == (p == k - 1);
    }
    if (!ok) {
      decline(LaneDecline::kDelimiter, op_at(k - 1, 0).opcode);
      st.declines.push_back(*why);
      continue;
    }

    // Lanes identical down to their immediates and their external slots are
    // one op once CSE runs, and the fused form evaluates all L of them. That
    // is the whole cost of fusing a bucket the const pool already collapsed.
    std::unordered_set<uint64_t> lane_hash;
    for (int64_t l = 0; l < L; ++l) {
      uint64_t h = 1469598103934665603ull;
      const auto mix = [&h](int64_t v) {
        h = (h ^ (uint64_t)v) * 1099511628211ull;
      };
      for (int p = 0; p < k; ++p) {
        const Op& o = op_at(p, l);
        const Pos& ap = pos[(size_t)p];
        for (int j = 0; j < o.n_in; ++j)
          mix(ap.ins[(size_t)j].kind == InKind::kLaneLocal ? -1 : o.in[j]);
        for (int64_t m = 0; m < o.n_idata; ++m) mix(o.idata[m]);
      }
      lane_hash.insert(h);
    }
    const int64_t distinct = (int64_t)lane_hash.size();

    int64_t added = 0, ops_out = 0, lane_elems = 0;
    for (int p = 0; p < k; ++p) {
      const Pos& ap = pos[(size_t)p];
      for (size_t j = 0; j < ap.ins.size(); ++j)
        if (ap.ins[j].tile_wide) {
          ++ops_out;
          added += L * g.slots[(size_t)op_at(p, 0).in[j]].len;
        }
      switch (ap.emit) {
        case Emit::kElide:
          break;
        case Emit::kSlice:
          ++ops_out;
          added += L * ap.width;  // contiguous: no index array, no scatter
          lane_elems += 2 * ap.width;
          break;
        case Emit::kGather:
          ++ops_out;
          added += 2 * L * ap.width;  // gathered forward, scattered back
          lane_elems += 2 * ap.width;
          break;
        case Emit::kTermWiden:
          ops_out += 2;
          lane_elems += 2 * ap.width;
          break;
        case Emit::kShared:
          ++ops_out;
          break;
        case Emit::kEltDensity:
          ops_out += ap.rows > 1 ? 2 : 1;
          lane_elems += ap.rows * kDensityElem;
          if (ap.rows > 1 && elt_costs_per_element(op_at(p, 0).opcode))
            added += L * ap.rows * kDensityElem;
          break;
        case Emit::kTermDensity:
          ++ops_out;
          lane_elems += ap.rows * kDensityElem;
          break;
        default:
          ++ops_out;
          lane_elems += 2 * ap.width;
          break;
      }
    }
    added += ops_out * kOpCost + (L - distinct) * lane_elems;
    if (distinct * (int64_t)k * kOpCost <= added + kPartitionMargin) {
      ++st.declined;
      decline(LaneDecline::kCost, op_at(k - 1, 0).opcode);
      st.declines.push_back(*why);
      continue;
    }

    // ---- emit ---------------------------------------------------------
    std::vector<Op> out_ops;
    out_ops.reserve((size_t)ops_out);
    // The fused lpmf's outcome vector is the lanes' immediates, laid out the
    // way the kernel unpacks them: one flat array, or IntGroups with every
    // group widened to the fused length.
    const auto attach_outcomes = [&](Op& o, int p, int64_t w) {
      if (!has_op_trait(o.opcode, op_trait::kRerollIdataDensity)) return;
      const Op& t = op_at(p, 0);
      std::vector<int> v;
      if (!has_int_groups(o.opcode)) {
        v.reserve((size_t)(L * w));
        for (int64_t l = 0; l < L; ++l)
          for (int64_t e = 0; e < w; ++e) v.push_back(op_at(p, l).idata[e]);
      } else {
        const int n_groups = binomial_groups(t).n;
        for (int k = 0; k < n_groups; ++k) {
          v.push_back((int)(L * w));
          for (int64_t l = 0; l < L; ++l) {
            const IntGroup g = binomial_groups(op_at(p, l)).group[k];
            for (int64_t e = 0; e < w; ++e) v.push_back(g.at(e));
          }
        }
        v.push_back(0);  // no group is a scalar once widened
      }
      attach_idata(o, std::move(v));
    };
    const auto swap_terms = [&](int p, int new_term) {
      std::vector<int> dead;
      for (int64_t l = 0; l < L; ++l) dead.push_back(op_at(p, l).out);
      retired.retire(dead, new_term, term_set);
    };

    for (int p = 0; p < k; ++p) {
      const Op& t = op_at(p, 0);
      Pos& ap = pos[(size_t)p];
      // The base's own read, materialized (a slice or a gather) or not
      // (elision: the fused consumer reads the base directly).
      if (ap.emit == Emit::kElide || ap.emit == Emit::kSlice ||
          ap.emit == Emit::kGather) {
        if (ap.emit == Emit::kElide) {
          ap.out = t.in[0];
        } else {
          Op rd;
          rd.opcode = ap.emit == Emit::kSlice ? OP_SLICE : OP_GATHER;
          rd.n_in = 1;
          rd.in[0] = t.in[0];
          rd.out = g.add_slot(L * ap.width, false);
          attach_idata(rd, std::move(ap.idx));
          ap.out = rd.out;
          out_ops.push_back(rd);
        }
        continue;
      }
      Op op = t;  // opcode, variant and immediates carry over
      // A wide shared operand tiled tail-to-tail across the fused vector's
      // lane-major order: mode {width, count, 1} (rep_matrix's column-vector
      // case, elementwise.cpp's rep_mat_fwd). partition's fused reads are
      // always lane-major (an explicit index list or a lane-major base), so
      // this is the only mode a bucket ever needs.
      // A scalar (a stored value) becomes OP_REP_VEC.
      const auto tile_wide = [&](int base) {
        const int64_t w = g.slots[(size_t)base].len;
        Op rep;
        rep.opcode = w == 1 ? OP_REP_VEC : OP_REP_MAT;
        rep.n_in = 1;
        rep.in[0] = base;
        rep.out = g.add_slot(L * w, false);
        if (w != 1) attach_idata(rep, std::vector<int>{(int)w, (int)L, 1});
        out_ops.push_back(rep);
        return rep.out;
      };
      for (int j = 0; j < t.n_in; ++j) {
        const PosIn& in = ap.ins[(size_t)j];
        switch (in.kind) {
          case InKind::kInvariant:
            if (in.tile_wide) op.in[j] = tile_wide(t.in[j]);
            break;
          case InKind::kLaneLocal:
            op.in[j] = pos[(size_t)in.producer].out;
            if (in.tile_wide) op.in[j] = tile_wide(op.in[j]);
            break;
          case InKind::kConstLanes: {
            const int cs = g.add_slot(L, false);
            fills.emplace_back(cs, in.values);
            op.in[j] = cs;
            break;
          }
        }
      }
      switch (ap.emit) {
        case Emit::kShared:
          ap.out = op.out;  // lane 0's own slot, written once
          break;
        case Emit::kRowSum:
          op.opcode = OP_SUM_ROWS;
          op.out = g.add_slot(L, false);
          attach_idata(
              op, std::vector<int>{(int)pos[(size_t)ap.ins[0].producer].width});
          ap.out = op.out;
          break;
        case Emit::kEltDensity:
          op.variant = elementwise_density(op.variant);
          op.out = g.add_slot(L * ap.rows, false);
          attach_outcomes(op, p, ap.rows);
          ap.out = op.out;
          break;
        case Emit::kTermDensity:
          op.out = g.add_slot(1, false);
          if (op.opcode == OP_CATEGORICAL) op.variant |= kCategoricalRows;
          attach_outcomes(op, p, ap.rows);
          ap.out = op.out;
          break;
        case Emit::kStore:
          op.opcode = ap.idx.size() == 1 ? OP_SET_SLICE_INPLACE
                                         : OP_SET_SLICE_STRIDED_INPLACE;
          op.out = t.in[0];
          attach_idata(op, std::move(ap.idx));
          ap.out = op.out;
          break;
        default:  // kWiden, kTermWiden
          op.out = g.add_slot(L * ap.width, false);
          ap.out = op.out;
          break;
      }
      out_ops.push_back(op);
      if (ap.emit == Emit::kEltDensity && ap.rows > 1) {
        Op rows;
        rows.opcode = OP_SUM_ROWS;
        rows.n_in = 1;
        rows.in[0] = op.out;
        rows.out = g.add_slot(L, false);
        attach_idata(rows, std::vector<int>{(int)ap.rows});
        out_ops.push_back(rows);
        ap.out = rows.out;
      } else if (ap.emit == Emit::kTermDensity) {
        swap_terms(p, op.out);
      } else if (ap.emit == Emit::kTermWiden) {
        Op sum;
        sum.opcode = OP_SUM_VEC;
        sum.variant = (uint8_t)SumGrouping::Pairwise;
        sum.n_in = 1;
        sum.in[0] = op.out;
        sum.out = g.add_slot(1, false);
        out_ops.push_back(sum);
        swap_terms(p, sum.out);
      }
    }

    for (int id : ids)
      for (size_t u = lanes[(size_t)id].begin; u < lanes[(size_t)id].end; ++u)
        dropped[u] = 1;
    emit_at[first_begin] = (int)emitted.size();
    emitted.push_back(std::move(out_ops));
    ++st.groups;
    st.lanes += (int)L;
  }

  retired.apply(target_terms);
  st.term_steps = retired.steps;
  if (st.groups == 0) return st;
  std::vector<Op> result;
  result.reserve(n_ops);
  for (size_t u = 0; u < n_ops; ++u) {
    if (emit_at[u] >= 0) {
      const std::vector<Op>& ops = emitted[(size_t)emit_at[u]];
      result.insert(result.end(), ops.begin(), ops.end());
    }
    if (!dropped[u]) result.push_back(g.ops[u]);
  }
  g.ops = std::move(result);
  return st;
}

void print_lane_declines(const std::vector<LaneDeclineRecord>& declines,
                         const char* pass, const char* graph) {
  char line[512];
  for (const LaneDeclineRecord& d : declines) {
    std::snprintf(line, sizeof line,
                  "LANES {\"graph\":\"%s\",\"pass\":\"%s\",\"op\":%lld,"
                  "\"lanes\":%lld,\"period\":%lld,\"opcode\":\"%s\","
                  "\"reason\":\"%s\"}",
                  graph, pass, (long long)d.op, (long long)d.lanes,
                  (long long)d.period, opcode_name(d.opcode),
                  lane_decline_text(d.why));
    emit_diagnostic(line);
  }
}

}  // namespace stanli
