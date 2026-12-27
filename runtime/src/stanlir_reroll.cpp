// pass_reroll_densities (stanli/stanlir_passes.hpp): a run of scalar density
// calls that an unrolled loop added to the target becomes one vector call.
//
// Lowering unrolls a loop whose rolled body needs the loop variable as a
// compile-time integer, such as a data index x[g[i]], or an integer outcome
// y[i] in a loop that branches, is nested or lies in an unrolled loop. (A
// straight-line loop passes y[i] as a runtime value; see
// Lowerer::runtime_outcome_density.) Each trip then leaves a copy of the
// body in the function's top-level region: a scalar density call whose
// result only its TargetAdd reads, and the scalar ops that compute the
// call's arguments. The trips of one loop are lanes of the same
// computation, so the k-th argument of every lane can be computed as one
// vector:
//
//   - the same value in every lane stays one scalar, which the vector call
//     broadcasts;
//   - a constant in every lane becomes a constant vector;
//   - an element of one container at a constant index in every lane becomes
//     a gather of those elements (or the container itself, or a run of it);
//   - an elementwise op (Unary, Binary, Ternary) with the same operator in
//     every lane becomes the same op on the vectors of its operands;
//   - any other scalar is concatenated from its lanes.
//
// The density kernels of op_trait::kMergeableAnyDensity define the vector
// call: the same opcode and variant, the lanes' outcomes concatenated in
// idata (followed by the header that every lane carries), and one lp, the
// sum of the lanes' terms. That is the call the graph engine made when it
// rerolled such a loop (reroll.cpp before StanLIR); the vector kernel adds
// the terms in its own order (pairwise_sum for bernoulli_logit, blocks of
// terms for some others), as it did there. A run is
// formed by the rules of pass_sum_density_runs: TargetAdds in the top-level
// region whose terms are scalar calls of one kernel, each read only by its
// TargetAdd, all equally deep, more than kPlainSumMax of them, and no other
// target increment between them. A print, reject or fatal error between two
// lanes also ends a run, since the vector call evaluates (and may reject)
// every lane where the last one was.
//
// The same lane rules rewrite a chain of Inserts that stores one scalar
// into each element of a container (`phi[i] = ...` unrolled): the container
// is the vector of the stored values.
//
// Lanes that compute equal values (the same pure op
// of equal operands, by value numbering) share one copy: a value equal in
// every lane is one scalar, and lanes with few distinct values gather them
// from one concatenation. A gather of a gather by constant indices reads the
// first gather's source.
//
// A run whose lanes compute few distinct terms (the
// same outcome and equal arguments, ch12_m12_4's 9,930 lanes of 7 terms)
// stays scalar: pass_cse merges the equal calls and pass_split_target_sums
// adds each distinct term once, times its count.
//
// A run may also be the TargetAdds of a call that
// has a rows form (rows_site: the scalar-outcome categorical), whose lanes
// read a vector of w elements. Its lanes are those of one call shape
// between two barriers, wherever they lie (an unrolled loop over responses
// to items with different numbers of categories interleaves the lanes of
// each width), and the vector call is the rows form over the lanes'
// vectors laid end to end. The lanes' vectors are computed as one vector
// of n * w elements by the same rules
// (wide_values), which also batch a Concat of pieces and the calls that
// have a grouped form (cumsum, softmax). pass_fuse_categorical_glm may then
// rewrite such rows as categorical_logit_glm calls.
//
#include <stanli/message_sink.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_cost_model.hpp>
#include <stanli/stanlir_passes.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <set>
#include <vector>

namespace stanli {
namespace ir {
namespace {

// A Concat holds at most this many operands (Op::n_in).
constexpr size_t kMaxLanes = 0xFFFF;
// Lane expressions deeper than this are concatenated from their lanes.
constexpr int kMaxDepth = 48;
// A run stays scalar for pass_cse when its lanes compute at most this many
// distinct terms, each at least kRepeatsMin times on average
// (Reroller::repeats).
constexpr size_t kRepeatedLanesMax = 512;
constexpr size_t kRepeatsMin = 3;
// Small single-element compound runs stay scalar when vectorizing them adds
// few elementwise ops to amortize gather/reduce overhead, or when an
// integer-outcome density with expensive lgamma(y + phi) terms repeats outcomes
// heavily enough for scalar CSE to win, unless unrolling would exceed the
// target cost model's L1I budget.
constexpr TargetCostModel kRerollCost = default_cost_model();

bool has_outcome_lgamma(uint16_t opcode) {
  return opcode == OP_NEG_BINOMIAL_LPMF || opcode == OP_NEG_BINOMIAL_2_LPMF ||
         opcode == OP_NEG_BINOMIAL_2_LOG_LPMF;
}

void walk(const Module& m, RegionId r, const std::function<void(OpId)>& f) {
  for (OpId oi : m.region(r).ops) {
    f(oi);
    const Op op = m.op(oi);
    for (uint16_t k = 0; k < op.n_regions; ++k) walk(m, op.region_id(k), f);
  }
}

class Reroller {
 public:
  Reroller(Module& m, uint32_t fn)
      : m_(m), fn_(fn), body_(m.functions[fn].body), b_(m) {
    b_.set_region(body_);
    trace_ = debug_env("STANLI_REROLL_TRACE") != nullptr;
  }

  int run() {
    index();
    int done = 0;
    // Insert chains first: a density run often reads the container that
    // one builds.
    {
      Splice splice;
      for (const Chain& chain : find_chains()) done += rewrite(chain, splice);
      if (splice.any_gone) {
        apply(splice);
        index();
      }
    }
    {
      Splice splice;
      for (const Run& run : find_runs()) done += rewrite(run, splice);
      if (splice.any_gone) {
        apply(splice);
        index();
      }
    }
    Splice splice;
    for (const Compound& c : find_compounds()) done += rewrite(c, splice);
    if (splice.any_gone) apply(splice);
    return done;
  }

 private:
  struct Run {
    std::vector<size_t> at;  // body positions of the TargetAdds
    uint32_t site = 0;       // the first lane's site
    bool rows = false;       // the lanes of a call that has a rows form
  };
  struct Lanes {
    ValueId v;
    bool invariant = false;  // v is one scalar that every lane reads
  };
  // A chain of Inserts that stores one scalar into distinct elements of a
  // container, each Insert the only reader of the one before.
  struct Chain {
    ValueId init;
    std::vector<size_t> at;        // body positions of the Inserts
    std::vector<int32_t> indices;  // flat index written by each Insert
    std::vector<ValueId> vals;     // stored values, in chain order
    int64_t container_len = 0;
    bool full = false;
  };
  // The lanes of one compound term shape (find_compounds): the body
  // positions of their TargetAdds and the terms that the TargetAdds read.
  struct Compound {
    std::vector<size_t> at;
    std::vector<ValueId> roots;
  };
  // New ops by the body position that they go before, and the body
  // positions that go.
  struct Splice {
    std::vector<std::vector<OpId>> before;
    std::vector<uint8_t> gone;
    bool any_gone = false;
    void mark_gone(size_t p) {
      if (p >= gone.size()) gone.resize(p + 1, 0);
      gone[p] = 1;
      any_gone = true;
    }
  };

  // Starts a rewrite whose new ops go before body position `at`.
  struct Pending {
    size_t region_ops;
    Builder::Mark mark;
  };
  Pending start() {
    memo_.clear();
    gather_memo_.clear();
    leaves_ = gathers_ = vector_ops_ = 0;
    return Pending{m_.region(body_).ops.size(), b_.mark()};
  }
  void finish(const Pending& p, size_t at, Splice& splice) {
    std::vector<OpId>& ops = m_.region(body_).ops;
    if (at >= splice.before.size()) splice.before.resize(at + 1);
    std::vector<OpId>& slot = splice.before[at];
    slot.insert(slot.end(), ops.begin() + (ptrdiff_t)p.region_ops, ops.end());
    ops.resize(p.region_ops);
    sync_index_sizes();
  }

  void apply(const Splice& splice) {
    std::vector<OpId> out;
    out.reserve(body_ops_.size());
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      if (p < splice.before.size() && !splice.before[p].empty())
        out.insert(out.end(), splice.before[p].begin(), splice.before[p].end());
      if (p >= splice.gone.size() || !splice.gone[p])
        out.push_back(body_ops_[p]);
    }
    m_.region(body_).ops = std::move(out);
  }

  int rewrite(const Run& run, Splice& splice) {
    if (repeats(run)) {
      if (trace_)
        ::stanli::emit_diagnosticf(
            "reroll: %s x%zu left to CSE: few distinct lanes",
            opcode_name(m_.sites[run.site].opcode), run.at.size());
      return 0;
    }
    const Pending p = start();
    if (!(run.rows ? emit_rows(run) : emit(run))) {
      b_.rollback(p.mark);
      return 0;
    }
    finish(p, run.at.back(), splice);
    for (size_t q : run.at) {
      splice.mark_gone(q);
      const int32_t dp = def_pos_of(m_.in(m_.op(body_ops_[q]), 0));
      if (dp >= 0) splice.mark_gone((size_t)dp);
    }
    if (trace_)
      ::stanli::emit_diagnosticf(
          "reroll: %s x%zu leaves=%d gathers=%d vector_ops=%d",
          opcode_name(m_.sites[run.site].opcode), run.at.size(), leaves_,
          gathers_, vector_ops_);
    return 1;
  }

  int rewrite_density_slices(const Chain& chain, Splice& splice) {
    const size_t m = chain.at.size();
    std::vector<std::vector<int64_t>> keys(m);
    std::vector<std::vector<size_t>> owns(m);
    std::vector<int> dens_count(m, 0);
    for (size_t k = 0; k < m; ++k) {
      if (!is_node(chain.vals[k])) continue;
      bool wide = false;
      shape(chain.vals[k], keys[k], owns[k], &dens_count[k], &wide);
    }
    int rewritten = 0;
    std::vector<uint8_t> slice_ops(body_ops_.size(), 0);
    std::vector<size_t> slice_keys;
    for (size_t lo = 0; lo < m;) {
      if (dens_count[lo] == 0) {
        ++lo;
        continue;
      }
      size_t hi = lo + 1;
      while (hi < m && dens_count[hi] > 0 && keys[hi] == keys[lo]) ++hi;
      const size_t len = hi - lo;
      if ((int64_t)len <= kPlainSumMax) {
        lo = hi;
        continue;
      }
      std::vector<std::pair<int32_t, size_t>> order;
      order.reserve(len);
      for (size_t j = lo; j < hi; ++j) order.emplace_back(chain.indices[j], j);
      std::sort(order.begin(), order.end());
      const int32_t run_start = order[0].first;
      bool contiguous = true;
      for (size_t r = 0; r < len; ++r)
        contiguous = contiguous && order[r].first == run_start + (int32_t)r;
      if (!contiguous) {
        lo = hi;
        continue;
      }
      for (size_t sk : slice_keys) slice_ops[sk] = 0;
      slice_keys.clear();
      auto mark_slice = [&](size_t pos) {
        if (pos >= slice_ops.size()) slice_ops.resize(pos + 1, 0);
        if (!slice_ops[pos]) {
          slice_ops[pos] = 1;
          slice_keys.push_back(pos);
        }
      };
      size_t min_pos = chain.at[lo];
      const size_t max_pos = chain.at[hi - 1];
      for (size_t j = lo; j < hi; ++j) {
        mark_slice(chain.at[j]);
        min_pos = std::min(min_pos, chain.at[j]);
        for (size_t q : owns[j]) {
          mark_slice(q);
          min_pos = std::min(min_pos, q);
        }
      }
      bool quiet = true;
      for (size_t p = min_pos; quiet && p < max_pos; ++p) {
        if (p < slice_ops.size() && slice_ops[p]) continue;
        if (barrier(body_ops_[p])) quiet = false;
      }
      if (!quiet) {
        lo = hi;
        continue;
      }
      std::vector<ValueId> ordered_vals(len);
      for (size_t r = 0; r < len; ++r)
        ordered_vals[r] = chain.vals[order[r].second];
      const Pending p = start();
      const Lanes l = node_lanes(ordered_vals);
      if (!l.v.valid()) {
        b_.rollback(p.mark);
        lo = hi;
        continue;
      }
      const ValueId slice_init = m_.in(m_.op(body_ops_[chain.at[lo]]), 0);
      const ValueId slice_last = m_.out(m_.op(body_ops_[max_pos]));
      Type t = m_.type(slice_last);
      ValueId v = l.v;
      if (l.invariant)
        v = b_.broadcast(v, vec_type((int64_t)len, m_.type(v).flags));
      ValueId res;
      if ((int64_t)len == chain.container_len) {
        if (t.rank != 1) {
          t.flags = (uint8_t)(m_.type(v).flags & kStaticVar);
          v = b_.reshape(v, t);
        }
        res = v;
      } else {
        res = b_.insert_run(slice_init, b_.constant_i32(run_start), v);
      }
      finish(p, max_pos, splice);
      replace_uses(slice_last, res);
      for (size_t q : slice_keys) splice.mark_gone(q);
      for (size_t j = lo; j < hi; ++j) {
        Type& dead_t = m_.types[m_.out(m_.op(body_ops_[chain.at[j]])).v];
        dead_t = Type::scalar(dead_t.elem);
      }
      if (trace_)
        ::stanli::emit_diagnosticf(
            "reroll: density insert chain x%zu (start=%d/%lld) leaves=%d "
            "gathers=%d vector_ops=%d",
            len, run_start, (long long)chain.container_len, leaves_, gathers_,
            vector_ops_);
      ++rewritten;
      lo = hi;
    }
    return rewritten;
  }

  int rewrite(const Chain& chain, Splice& splice) {
    if (const int n = rewrite_density_slices(chain, splice); n > 0) return n;
    if (!chain.full) return 0;
    std::vector<ValueId> by_index((size_t)chain.container_len);
    for (size_t k = 0; k < chain.at.size(); ++k)
      by_index[(size_t)chain.indices[k]] = chain.vals[k];
    const Pending p = start();
    const Lanes l = lanes(by_index, 0);
    if (!l.v.valid()) {
      b_.rollback(p.mark);
      return 0;
    }
    const ValueId last = m_.out(m_.op(body_ops_[chain.at.back()]));
    Type t = m_.type(last);
    ValueId v = l.v;
    if (l.invariant)
      v = b_.broadcast(v, vec_type((int64_t)by_index.size(), m_.type(v).flags));
    if (t.rank != 1) {
      t.flags = (uint8_t)(m_.type(v).flags & kStaticVar);
      v = b_.reshape(v, t);
    }
    finish(p, chain.at.back(), splice);
    replace_uses(last, v);
    for (size_t q : chain.at) {
      splice.mark_gone(q);
      // layout_values gives every value of the module storage, read or
      // not: a removed version keeps one element, not the container.
      Type& dead_t = m_.types[m_.out(m_.op(body_ops_[q])).v];
      dead_t = Type::scalar(dead_t.elem);
    }
    if (trace_)
      ::stanli::emit_diagnosticf(
          "reroll: insert chain x%zu leaves=%d gathers=%d "
          "vector_ops=%d",
          chain.at.size(), leaves_, gathers_, vector_ops_);
    return 1;
  }

  // Whether a run's lanes compute few distinct
  // terms: the same outcome and equal arguments (by value numbering) in
  // most lanes. pass_cse then merges the equal calls, and
  // pass_split_target_sums adds each distinct term once, times its count,
  // which costs far less than a vector call that evaluates every lane
  // (ch12_m12_4: 9,930 lanes of 7 terms).
  bool repeats(const Run& run) {
    std::set<std::vector<int64_t>> distinct;
    std::vector<int64_t> key;
    for (size_t q : run.at) {
      const Op call = *def(m_.in(m_.op(body_ops_[q]), 0));
      const KernelSite& s = m_.sites[call.aux];
      key.assign(s.idata.begin(), s.idata.end());
      for (int k = 0; k < call.n_in; ++k) {
        const uint32_t x = number(m_.in(call, k));
        if (x == kNone) return false;
        key.push_back(x);
      }
      distinct.insert(key);
      if (distinct.size() > kRepeatedLanesMax) return false;
    }
    return distinct.size() <= kRepeatedLanesMax &&
           distinct.size() * kRepeatsMin <= run.at.size();
  }

  // Every reader of `from` reads `to` instead.
  void replace_uses(ValueId from, ValueId to) {
    walk(m_, body_, [&](OpId oi) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_in; ++k)
        if (m_.operands[op.first_in + (uint32_t)k] == from)
          m_.operands[op.first_in + (uint32_t)k] = to;
    });
    for (ValueId& r : m_.functions[fn_].results)
      if (r == from) r = to;
  }

  // The constant linear index of an Extract or Insert of `base` whose
  // indices are operands [first, first + rank).
  bool linear_index(const Op& op, int first, const Type& bt,
                    int32_t* out) const {
    int64_t linear = 0, stride = 1;
    for (int k = 0; k < bt.rank; ++k) {
      double i;
      if (!const_scalar(m_.in(op, first + k), &i)) return false;
      if (!(i >= 0 && i < bt.dims[(size_t)k]) || i != (double)(int64_t)i)
        return false;
      linear += (int64_t)i * stride;
      stride *= bt.dims[(size_t)k];
    }
    *out = (int32_t)linear;
    return true;
  }

  static bool indexable(const Type& t) {
    return t.elem == Elem::F64 && (t.rank == 1 || t.rank == 2);
  }

  std::vector<Chain> find_chains() const {
    std::vector<Chain> chains;
    const auto insert_at = [&](size_t p) {
      const Op op = m_.op(body_ops_[p]);
      return op.kind == OpKind::Insert && !(op.law & kInsertRun) &&
             op.n_out == 1 && indexable(m_.type(m_.in(op, 0))) &&
             op.n_in == 2 + m_.type(m_.in(op, 0)).rank;
    };
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      if (!insert_at(p)) continue;
      // A chain starts at an Insert whose container no chain Insert made.
      {
        const ValueId x = m_.in(m_.op(body_ops_[p]), 0);
        const int32_t q = def_pos_of(x);
        if (q >= 0 && insert_at((size_t)q) && uses_of(x) == 1) continue;
      }
      Chain c;
      c.init = m_.in(m_.op(body_ops_[p]), 0);
      const Type bt = m_.type(c.init);
      const int64_t n = bt.size();
      c.container_len = n;
      std::vector<uint8_t> seen((size_t)n, 0);
      size_t q = p;
      bool ok = true;
      while (true) {
        const Op op = m_.op(body_ops_[q]);
        int32_t i;
        const ValueId v = m_.in(op, op.n_in - 1);
        if (!linear_index(op, 1, bt, &i) || seen[(size_t)i] || !scalar_f64(v)) {
          ok = false;
          break;
        }
        seen[(size_t)i] = 1;
        c.at.push_back(q);
        c.indices.push_back(i);
        c.vals.push_back(v);
        const ValueId y = m_.out(op);
        const int32_t next = consumer_of(y);
        if (uses_of(y) != 1 || next < 0 || !insert_at((size_t)next)) break;
        q = (size_t)next;
      }
      if (!ok || (int64_t)c.at.size() <= kPlainSumMax ||
          c.at.size() > kMaxLanes)
        continue;
      c.full = (int64_t)c.at.size() == n;
      chains.push_back(std::move(c));
    }
    return chains;
  }

  void index() {
    body_ops_ = m_.region(body_).ops;
    const size_t n = m_.types.size();
    def_op_.assign(n, OpId{});
    def_pos_.assign(n, -1);
    uses_.assign(n, 0);
    walk(m_, body_, [&](OpId oi) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_in; ++k) ++uses_[m_.in(op, k).v];
      for (int k = 0; k < op.n_out; ++k) def_op_[m_.out(op, k).v] = oi;
    });
    for (ValueId v : m_.functions[fn_].results) ++uses_[v.v];
    consumer_.assign(n, -1);
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const Op op = m_.op(body_ops_[p]);
      for (int k = 0; k < op.n_out; ++k) def_pos_[m_.out(op, k).v] = (int32_t)p;
      if (op.kind == OpKind::Insert) consumer_[m_.in(op, 0).v] = (int32_t)p;
    }
  }

  // Keep value-indexed tables sized to m_.types after mid-phase emissions.
  void sync_index_sizes() {
    const size_t n = m_.types.size();
    if (n > def_op_.size()) def_op_.resize(n, OpId{});
    if (n > def_pos_.size()) def_pos_.resize(n, -1);
    if (n > uses_.size()) uses_.resize(n, 0);
    if (n > consumer_.size()) consumer_.resize(n, -1);
  }
  int32_t def_pos_of(ValueId v) const {
    return v.v < def_pos_.size() ? def_pos_[v.v] : -1;
  }
  uint32_t uses_of(ValueId v) const {
    return v.v < uses_.size() ? uses_[v.v] : 0;
  }
  int32_t consumer_of(ValueId v) const {
    return v.v < consumer_.size() ? consumer_[v.v] : -1;
  }

  bool scalar_f64(ValueId v) const {
    const Type& t = m_.type(v);
    return t.size() == 1 && t.elem == Elem::F64;
  }

  // The site of the density call that is a TargetAdd's whole term. `rows`
  // tells whether it is a call that has a rows form.
  bool density_term(const Op& ta, uint32_t* site, bool* rows) const {
    if (ta.kind != OpKind::TargetAdd || ta.n_in != 1) return false;
    const ValueId x = m_.in(ta, 0);
    const std::optional<Op> call_opt = def(x);
    if (!scalar_f64(x) || uses_of(x) != 1 || def_pos_of(x) < 0 || !call_opt)
      return false;
    const Op call = *call_opt;
    if (call.kind != OpKind::CallKernel ||
        call.sub != (uint16_t)KernelCall::Forward || call.n_out != 1)
      return false;
    const KernelSite& s = m_.sites[call.aux];
    *site = call.aux;
    KernelSite r;
    *rows = !(call.flags & kEffect) && rows_site(s, 1, &r) && r.out_len == 1;
    if (*rows) return true;
    if (!has_op_trait(s.opcode, op_trait::kMergeableAnyDensity) ||
        is_grouped_int_density(s.opcode) || s.udata || s.stateful ||
        DensityMode::of(s.variant).elementwise)
      return false;
    const bool outcomes =
        has_op_trait(s.opcode, op_trait::kMergeableIdataDensity);
    const size_t header = (size_t)outcome_idata_header(s.opcode);
    if (s.idata.size() != (outcomes ? 1 + header : 0)) return false;
    // One term per lane: every argument is a scalar, except the cutpoints
    // of an ordered density (the header's), which every lane must share.
    for (int k = 0; k < call.n_in; ++k)
      if (m_.type(m_.in(call, k)).size() != 1 && (header == 0 || k == 0))
        return false;
    return true;
  }

  // Lanes of one run call the same kernel the same way: only the outcome
  // and the arguments' values differ.
  bool same_call(uint32_t a, uint32_t b) const {
    const KernelSite& x = m_.sites[a];
    const KernelSite& y = m_.sites[b];
    if (x.opcode != y.opcode || x.variant != y.variant || x.n_in != y.n_in ||
        x.adjoint_mask != y.adjoint_mask || x.idata.size() != y.idata.size())
      return false;
    for (size_t k = 1; k < x.idata.size(); ++k)
      if (x.idata[k] != y.idata[k]) return false;
    return true;
  }

  static bool observable(const Op& op) {
    return (op.kind == OpKind::Print || op.kind == OpKind::Reject ||
            op.kind == OpKind::FatalError) &&
           (op.flags & kEffect) != 0;
  }

  // An op that a run's density calls must not move past: one that prints
  // or stops the program, or whose regions add to the target or do so.
  bool barrier(OpId oi) const {
    const Op op = m_.op(oi);
    if (observable(op)) return true;
    bool found = false;
    for (uint16_t k = 0; k < op.n_regions; ++k)
      walk(m_, op.region_id(k), [&](OpId x) {
        const Op inner = m_.op(x);
        if (inner.kind == OpKind::TargetAdd || observable(inner)) found = true;
      });
    return found;
  }

  // pass_sum_density_runs's depth: the longest chain of body ops that leads
  // to an op. A term that a value carried from trip to trip reaches is
  // deeper on every trip, so a recurrence does not form a run.
  std::vector<int64_t> depths() const {
    std::vector<int64_t> depth(body_ops_.size(), 0);
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const Op op = m_.op(body_ops_[p]);
      int64_t d = 0;
      for (int k = 0; k < op.n_in; ++k) {
        const int32_t q = def_pos_of(m_.in(op, k));
        if (q >= 0) d = std::max(d, depth[(size_t)q] + 1);
      }
      depth[p] = d;
    }
    return depth;
  }

  std::vector<Run> find_runs() const {
    const std::vector<int64_t> depth = depths();
    std::vector<Run> runs;
    Run cur;
    int64_t cur_depth = 0;
    const auto keep = [&](const Run& r) {
      if ((int64_t)r.at.size() > kPlainSumMax && r.at.size() <= kMaxLanes)
        runs.push_back(r);
    };
    const auto close = [&] {
      keep(cur);
      cur = Run{};
    };
    // The open runs of calls with a rows form, by call shape and depth.
    std::map<std::vector<int64_t>, Run> open;
    const auto close_rows = [&] {
      for (const auto& kv : open) keep(kv.second);
      open.clear();
    };
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const Op op = m_.op(body_ops_[p]);
      if (op.kind == OpKind::TargetAdd) {
        uint32_t site = 0;
        bool rows = false;
        if (!density_term(op, &site, &rows) || rows) {
          if (rows) {
            const KernelSite& s = m_.sites[site];
            std::vector<int64_t> key{depth[(size_t)def_pos_of(m_.in(op, 0))],
                                     s.opcode, s.variant, s.adjoint_mask};
            key.insert(key.end(), s.in_len.begin(), s.in_len.end());
            Run& r = open[key];
            if (r.at.empty()) r = Run{{}, site, true};
            r.at.push_back(p);
          }
          close();
          continue;
        }
        const int64_t d = depth[(size_t)def_pos_of(m_.in(op, 0))];
        if (!cur.at.empty() && (!same_call(cur.site, site) || cur_depth != d))
          close();
        if (cur.at.empty()) cur.site = site;
        cur_depth = d;
        cur.at.push_back(p);
      } else if (barrier(body_ops_[p])) {
        close();
        close_rows();
      }
    }
    close();
    close_rows();
    return runs;
  }

  std::optional<Op> def(ValueId v) const {
    if (v.v >= def_op_.size() || !def_op_[v.v].valid()) return std::nullopt;
    return m_.op(def_op_[v.v]);
  }

  bool const_scalar(ValueId v, double* x) const {
    const std::optional<Op> op = def(v);
    if (!op || op->kind != OpKind::Const || m_.type(v).size() != 1)
      return false;
    *x = m_.pool[op->aux];
    return true;
  }

  Type vec_type(int64_t n, uint8_t flags) const {
    Type t = Type::vec((int32_t)n);
    t.flags = (uint8_t)(flags & kStaticVar);
    return t;
  }
  uint8_t static_var(const std::vector<ValueId>& xs) const {
    uint8_t f = 0;
    for (ValueId x : xs) f |= (uint8_t)(m_.type(x).flags & kStaticVar);
    return f;
  }
  // The rows of n lanes, emitted in the current region (RowEmitter).
  RowEmitter rows_of(size_t n) {
    return RowEmitter{
        m_, (int64_t)n,
        [this](OpKind kind, uint16_t sub, const std::vector<ValueId>& ins,
               Type t, uint32_t aux, uint8_t law, uint8_t flags) {
          ++(kind == OpKind::Gather ? gathers_ : vector_ops_);
          return b_.emit1(kind, sub, ins, t, aux, law, flags);
        },
        [this](const std::vector<int32_t>& idx) {
          return b_.constant_ivec(idx);
        }};
  }

  // A number for each value that names its value: values with one number
  // are the same pure op of values with one number (or one constant), so
  // they are equal. A value of any other op is its own number.
  uint32_t number(ValueId v, int depth = 0) {
    if (numbers_.size() < m_.types.size())
      numbers_.resize(m_.types.size(), kUnset);
    uint32_t& slot = numbers_[v.v];
    if (slot != kUnset) return slot;
    const Type& t = m_.type(v);
    std::vector<int64_t> key{(int64_t)t.elem, t.rank,
                             (int64_t)(t.flags & kStaticVar)};
    for (int k = 0; k < 4; ++k) key.push_back(t.dims[(size_t)k]);
    const std::optional<Op> op = def(v);
    const auto itself = [&] {
      key.push_back(-1);
      key.push_back(v.v);
    };
    if (!op || op->n_out != 1 || op->n_regions != 0 ||
        (op->flags & kEffect) != 0 || depth > kMaxDepth) {
      itself();
    } else {
      key.insert(key.end(),
                 {(int64_t)op->kind, op->sub, op->aux, op->law, op->flags});
      switch (op->kind) {
        case OpKind::Const: {
          const int64_t n = t.size();
          for (int64_t k = 0; k < n; ++k) {
            const double x = m_.pool[op->aux + (uint32_t)k];
            int64_t bits;
            std::memcpy(&bits, &x, sizeof bits);
            key.push_back(bits);
          }
          key[key.size() - (size_t)n - 3] = 0;  // the pool offset
          break;
        }
        case OpKind::Arg:
        case OpKind::Extract:
        case OpKind::Gather:
        case OpKind::Reduce:
        case OpKind::Unary:
        case OpKind::Binary:
        case OpKind::Ternary:
        case OpKind::Cmp:
        case OpKind::Select:
        case OpKind::Cast:
        case OpKind::Concat:
        case OpKind::Broadcast:
        case OpKind::Reshape:
          for (int k = 0; k < op->n_in; ++k) {
            const uint32_t x = number(m_.in(*op, k), depth + 1);
            if (x == kNone) return numbers_[v.v] = kNone;
            key.push_back(x);
          }
          break;
        case OpKind::Insert:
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
        case OpKind::Copy:
        case OpKind::CheckIndex:
        case OpKind::DotRun:
        case OpKind::CustomVjp:
        case OpKind::Count_:
          itself();
          break;
      }
    }
    const auto it = names_.emplace(std::move(key), (uint32_t)names_.size());
    return numbers_[v.v] = it.first->second;
  }

  Lanes leaf(const std::vector<ValueId>& xs) {
    ++leaves_;
    // Lanes that compute few distinct values: each once, then a gather.
    // Flat vector for <= 32 distinct keys, promoting to dense vector beyond.
    static constexpr size_t kSmallRepCap = 32;
    std::vector<std::pair<uint32_t, int32_t>> rep_small;
    std::vector<int32_t> rep_dense;
    bool rep_is_dense = false;
    std::vector<ValueId> reps;
    std::vector<int32_t> which;
    for (ValueId x : xs) {
      const uint32_t k = number(x);
      if (k == kNone) break;
      int32_t slot = -1;
      if (!rep_is_dense) {
        for (const auto& kv : rep_small) {
          if (kv.first == k) {
            slot = kv.second;
            break;
          }
        }
        if (slot < 0) {
          slot = (int32_t)reps.size();
          reps.push_back(x);
          if (rep_small.size() < kSmallRepCap) {
            rep_small.emplace_back(k, slot);
          } else {
            uint32_t max_k = k;
            for (const auto& kv : rep_small)
              if (kv.first > max_k) max_k = kv.first;
            rep_dense.assign((size_t)max_k + 1, -1);
            for (const auto& kv : rep_small) rep_dense[kv.first] = kv.second;
            rep_dense[k] = slot;
            rep_small.clear();
            rep_is_dense = true;
          }
        }
      } else {
        if (k >= rep_dense.size()) rep_dense.resize((size_t)k + 1, -1);
        slot = rep_dense[k];
        if (slot < 0) {
          slot = (int32_t)reps.size();
          reps.push_back(x);
          rep_dense[k] = slot;
        }
      }
      which.push_back(slot);
    }
    if (which.size() == xs.size() && reps.size() * 2 <= xs.size()) {
      if (reps.size() == 1) return Lanes{reps[0], true};
      const ValueId distinct = b_.concat(reps);
      return Lanes{b_.gather(distinct, b_.constant_ivec(which)), false};
    }
    return Lanes{b_.concat(xs), false};
  }

  // The lanes' elements of one container, when every lane is an Extract of
  // it at constant indices.
  // The container that x reads one element of, at a constant linear index:
  // an Extract, or a Gather of one element.
  bool element_of(ValueId x, ValueId* base, int32_t* i) const {
    const std::optional<Op> op = def(x);
    if (!op || def_pos_of(x) < 0) return false;
    *base = m_.in(*op, 0);
    const Type bt = m_.type(*base);
    if (!indexable(bt)) return false;
    if (op->kind == OpKind::Extract)
      return op->n_in == 1 + bt.rank && linear_index(*op, 1, bt, i);
    double j;
    if (op->kind != OpKind::Gather || op->law != 0 || op->n_in != 2 ||
        m_.type(x).size() != 1 || !const_scalar(m_.in(*op, 1), &j) ||
        !(j >= 0 && j < (double)bt.size()) || j != (double)(int32_t)j)
      return false;
    *i = (int32_t)j;
    return true;
  }

  // The lanes' elements of one container, when every lane reads one
  // element of it at a constant index.
  bool extract_lanes(const std::vector<ValueId>& xs, Lanes* out) {
    ValueId base, b;
    int32_t i;
    if (!element_of(xs[0], &base, &i)) return false;
    const Type bt = m_.type(base);
    std::vector<int32_t> idx;
    idx.reserve(xs.size());
    for (ValueId x : xs) {
      if (!element_of(x, &b, &i) || b != base) return false;
      idx.push_back(i);
    }
    const int64_t n = (int64_t)idx.size();
    bool same = true;
    for (int64_t k = 1; k < n; ++k) same &= idx[(size_t)k] == idx[0];
    if (same) {
      // One element, read once: the first lane's own read.
      *out = Lanes{xs[0], true};
      return true;
    }
    ++gathers_;
    // A gather of a gather by constant indices reads the first gather's
    // source once.
    if (const std::optional<Op> g = def(base))
      if (g->kind == OpKind::Gather && (g->law == 0 || g->law == kGatherRun) &&
          g->n_in == 2)
        if (const std::optional<Op> c = def(m_.in(*g, 1))) {
          const bool is_run = (g->law & kGatherRun) != 0;
          if (c->kind == OpKind::Const &&
              m_.type(m_.in(*g, 1)).size() == (is_run ? 1 : bt.size())) {
            const ValueId src = m_.in(*g, 0);
            const int64_t src_len = m_.type(src).size();
            bool ok = m_.type(src).elem == Elem::F64;
            std::vector<int32_t> composed;
            for (int32_t i : idx) {
              const double j = is_run ? m_.pool[c->aux] + (double)i
                                      : m_.pool[c->aux + (uint32_t)i];
              ok &= j >= 0 && j < (double)src_len;
              composed.push_back((int32_t)j);
            }
            if (ok) {
              base = src;
              idx = std::move(composed);
            }
          }
        }
    const Type st = m_.type(base);
    bool run = true;
    for (int64_t k = 1; k < n; ++k) run &= idx[(size_t)k] == idx[0] + k;
    if (run && idx[0] == 0 && st.rank == 1 && st.dims[0] == n) {
      *out = Lanes{base, false};
      return true;
    }
    const auto hit = gather_memo_.find({base.v, idx});
    if (hit != gather_memo_.end()) {
      *out = Lanes{hit->second, false};
      return true;
    }
    ValueId v;
    if (run && st.rank == 1) {
      v = b_.gather_run(base, b_.constant_i32(idx[0]), (int32_t)n);
    } else {
      ValueId flat = base;
      if (st.rank != 1) {
        Type ft = Type::vec((int32_t)st.size());
        ft.flags = (uint8_t)(st.flags & kStaticVar);
        flat = b_.reshape(base, ft);
      }
      v = b_.gather(flat, b_.constant_ivec(idx));
    }
    gather_memo_.emplace(std::make_pair(base.v, idx), v);
    *out = Lanes{v, false};
    return true;
  }

  // One vector (or one shared scalar) for the k-th lane values `xs`.
  Lanes lanes(const std::vector<ValueId>& xs, int depth) {
    bool equal = true;
    for (ValueId x : xs) equal &= x == xs[0];
    if (equal) return Lanes{xs[0], true};
    for (ValueId x : xs)
      if (!scalar_f64(x)) return Lanes{};
    std::vector<uint32_t> key;
    key.reserve(xs.size());
    for (ValueId x : xs) key.push_back(x.v);
    const auto hit = memo_.find(key);
    if (hit != memo_.end()) return hit->second;
    const Lanes r = compute(xs, depth);
    memo_.emplace(std::move(key), r);
    return r;
  }

  // A real Unary, Binary or Ternary op.
  static bool elementwise(const Op& op) {
    if (op.kind == OpKind::Binary)
      return (BinaryOp)op.sub < BinaryOp::IAdd ||
             (BinaryOp)op.sub > BinaryOp::TripCount;
    if (op.kind == OpKind::Unary)
      return (UnaryOp)op.sub != UnaryOp::INeg &&
             (UnaryOp)op.sub != UnaryOp::Not &&
             (UnaryOp)op.sub != UnaryOp::IAbs;
    return op.kind == OpKind::Ternary;
  }

  Lanes compute(const std::vector<ValueId>& xs, int depth) {
    const size_t n = xs.size();
    {
      std::vector<double> values(n);
      bool all = true;
      for (size_t k = 0; all && k < n; ++k)
        all = const_scalar(xs[k], &values[k]);
      if (all) return Lanes{b_.constant_vec(values), false};
    }
    Lanes out;
    if (extract_lanes(xs, &out)) return out;
    const std::optional<Op> first = def(xs[0]);
    if (!first) return leaf(xs);
    if (depth >= kMaxDepth || def_pos_of(xs[0]) < 0 || first->n_out != 1 ||
        first->n_regions != 0 || !elementwise(*first))
      return leaf(xs);
    // Every lane must be the same op, and read only here: a lane value with
    // another reader would be computed twice.
    for (ValueId x : xs) {
      const std::optional<Op> op = def(x);
      if (!op || def_pos_of(x) < 0 || uses_of(x) != 1 ||
          op->kind != first->kind || op->sub != first->sub ||
          op->aux != first->aux || op->law != first->law ||
          op->flags != first->flags || op->n_in != first->n_in)
        return leaf(xs);
      for (int k = 0; k < op->n_in; ++k)
        if (m_.type(m_.in(*op, k)).size() != 1) return leaf(xs);
    }
    std::vector<Lanes> args;
    bool all_invariant = true;
    for (int k = 0; k < first->n_in; ++k) {
      std::vector<ValueId> col(n);
      for (size_t l = 0; l < n; ++l) col[l] = m_.in(*def(xs[l]), k);
      const Lanes a = lanes(col, depth + 1);
      if (!a.v.valid()) return leaf(xs);
      all_invariant &= a.invariant;
      args.push_back(a);
    }
    if (all_invariant) {
      // The same op of the same values in every lane.
      return Lanes{xs[0], true};
    }
    std::vector<ValueId> ins;
    uint8_t flags = 0;
    for (const Lanes& a : args) {
      ValueId v = a.v;
      // Unary and Ternary take operands of one shape.
      if (a.invariant && first->kind != OpKind::Binary)
        v = b_.broadcast(v, vec_type((int64_t)n, m_.type(v).flags));
      flags |= m_.type(v).flags;
      ins.push_back(v);
    }
    ++vector_ops_;
    const ValueId y =
        b_.emit1(first->kind, first->sub, ins, vec_type((int64_t)n, flags),
                 first->aux, first->law, first->flags);
    return Lanes{y, false};
  }

  // ---- Compound terms ----
  //
  // A TargetAdd whose term combines density calls with elementwise ops, as
  // an unrolled loop over a data-dependent branch leaves them:
  //
  //   target += bernoulli_lpmf(1 | omega) + binomial_logit_lpmf(y[i] | T, e[i])
  //   target += log_sum_exp(bernoulli_lpmf(1 | omega)
  //                         + bernoulli_logit_lpmf(y[i] | p[i]),
  //                         bernoulli_lpmf(0 | omega))
  //
  // The term is a tree of nodes: scalars that only their parent reads,
  // computed by an elementwise op (those that compute() vectorizes) or by a
  // density call whose lane adds w elements (each argument has 1 or w
  // elements, each outcome group 1 or w). Everything else is a leaf, which
  // lanes() computes. TargetAdds whose terms have the same shape (the same
  // ops, sites and argument lengths, in the same tree, equally deep) are
  // lanes of one computation, collected as find_runs collects the lanes of
  // a rows call: between two barriers, whatever lies between them. With more
  // than kPlainSumMax lanes, each node becomes one vector op over the
  // lanes: an elementwise op the same op on its operands' vectors, a
  // density call its elementwise form over the n * w elements (the lanes'
  // outcomes concatenated, group by group), followed by a sum of each
  // lane's w elements. A density column whose lanes make the same call of
  // equal values (by number()) is one scalar call that the vector ops
  // broadcast. The lanes' terms are then summed pairwise, as main's graph
  // engine summed such a vector, into one TargetAdd. That adds the terms,
  // and the adjoints of shared values, in another order.
  //
  // Each vector call evaluates every lane where the scalar program
  // evaluated them lane by lane, so a call whose arguments are out of their
  // support still throws, Stan Math's std::domain_error, though possibly
  // for another lane or another density of the term, as the vector call
  // of a run reports another element.

  static bool elementwise_node(const Module& m, const Op& op) {
    if (op.n_out != 1 || op.n_regions != 0 || (op.flags & kEffect) ||
        !elementwise(op))
      return false;
    for (int k = 0; k < op.n_in; ++k) {
      const Type& t = m.type(m.in(op, k));
      if (t.size() != 1 || t.elem != Elem::F64) return false;
    }
    return true;
  }

  // The outcomes in a density site's idata: none for a real density, one
  // group, or the two integer groups of the binomials (density_layout.hpp's
  // [count, values..., count, values..., scalar_mask]).
  static bool outcome_groups(const KernelSite& s,
                             std::vector<std::vector<int32_t>>* out) {
    out->clear();
    const std::vector<int32_t>& d = s.idata;
    if (!has_op_trait(s.opcode, op_trait::kMergeableIdataDensity))
      return d.empty();
    if (!is_grouped_int_density(s.opcode)) {
      if (d.empty()) return false;
      out->push_back(d);
      return true;
    }
    if (d.empty()) return false;
    const int32_t mask = d.back();
    const size_t end = d.size() - 1;
    size_t at = 0;
    for (int k = 0; k < 2; ++k) {
      if (at >= end) return false;
      const int64_t c = d[at++];
      if (c < 1 || (size_t)c > end - at) return false;
      if (((mask >> k) & 1) && c != 1) return false;
      out->emplace_back(d.begin() + (ptrdiff_t)at,
                        d.begin() + (ptrdiff_t)(at + (size_t)c));
      at += (size_t)c;
    }
    return at == end && (mask >> 2) == 0;
  }

  // A density call that a compound term may hold, and the w elements that
  // its lane adds.
  bool density_node(const Op& op, int64_t* width) const {
    if (op.kind != OpKind::CallKernel ||
        op.sub != (uint16_t)KernelCall::Forward || op.n_out != 1 ||
        (op.flags & kEffect) || !scalar_f64(m_.out(op)))
      return false;
    const KernelSite& s = m_.sites[op.aux];
    if (!has_op_trait(s.opcode, op_trait::kMergeableAnyDensity) || s.udata ||
        s.stateful || DensityMode::of(s.variant).elementwise ||
        outcome_idata_header(s.opcode) != 0)
      return false;
    int64_t w = 1;
    const auto widen = [&](int64_t n) {
      if (n == 1) return true;
      if (n < 1 || (w != 1 && n != w)) return false;
      w = n;
      return true;
    };
    for (int k = 0; k < op.n_in; ++k) {
      const Type& t = m_.type(m_.in(op, k));
      if (t.elem != Elem::F64 || !widen(t.size())) return false;
    }
    std::vector<std::vector<int32_t>> groups;
    if (!outcome_groups(s, &groups)) return false;
    for (const auto& g : groups)
      if (!widen((int64_t)g.size())) return false;
    *width = w;
    return true;
  }

  bool is_node(ValueId x) const {
    if (!scalar_f64(x) || uses_of(x) != 1 || def_pos_of(x) < 0) return false;
    const std::optional<Op> op = def(x);
    if (!op) return false;
    int64_t w;
    return elementwise_node(m_, *op) || density_node(*op, &w);
  }

  // Appends the shape of node `x` to `key`, and its body position and its
  // nodes' to `own`. Counts the density calls; `wide` when one adds more
  // than one element or reads integer groups.
  void shape(ValueId x, std::vector<int64_t>& key, std::vector<size_t>& own,
             int* densities, bool* wide) const {
    const std::optional<Op> op_opt = def(x);
    if (!op_opt) return;
    const Op op = *op_opt;
    const int32_t dp = def_pos_of(x);
    if (dp >= 0) own.push_back((size_t)dp);
    int64_t w = 1;
    if (density_node(op, &w)) {
      const KernelSite& s = m_.sites[op.aux];
      ++*densities;
      *wide = *wide || w != 1 || is_grouped_int_density(s.opcode);
      key.insert(key.end(),
                 {-2, s.opcode, s.variant, s.adjoint_mask, op.n_in, w});
      std::vector<std::vector<int32_t>> groups;
      outcome_groups(s, &groups);
      key.push_back((int64_t)groups.size());
      for (const auto& g : groups) key.push_back((int64_t)g.size());
      if (is_grouped_int_density(s.opcode)) key.push_back(s.idata.back());
      for (int k = 0; k < op.n_in; ++k)
        key.push_back(m_.type(m_.in(op, k)).size());
      return;
    }
    key.insert(key.end(), {-3, (int64_t)op.kind, op.sub, op.aux, op.law,
                           op.flags, op.n_in});
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId c = m_.in(op, k);
      if (is_node(c))
        shape(c, key, own, densities, wide);
      else
        key.push_back(-4);
    }
  }

  std::vector<Compound> find_compounds() const {
    const std::vector<int64_t> depth = depths();
    std::vector<Compound> groups;
    std::map<std::vector<int64_t>, size_t> group_of;
    std::vector<bool> open;
    std::vector<int64_t> key;
    std::vector<size_t> own;
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const Op op = m_.op(body_ops_[p]);
      if (op.kind == OpKind::TargetAdd && op.n_in == 1 &&
          is_node(m_.in(op, 0))) {
        const ValueId x = m_.in(op, 0);
        key.clear();
        own.clear();
        int densities = 0;
        bool wide = false;
        shape(x, key, own, &densities, &wide);
        // A lone scalar density call is find_runs' term.
        if (densities == 0 || (own.size() == 1 && !wide)) continue;
        const int32_t dp = def_pos_of(x);
        if (dp < 0) continue;
        key.push_back(depth[(size_t)dp]);
        const auto it = group_of.emplace(key, groups.size());
        if (it.second || !open[it.first->second]) {
          it.first->second = groups.size();
          groups.emplace_back();
          open.push_back(true);
        }
        Compound& c = groups[it.first->second];
        c.at.push_back(p);
        c.roots.push_back(x);
      } else if (barrier(body_ops_[p])) {
        std::fill(open.begin(), open.end(), false);
      }
    }
    std::vector<Compound> out;
    for (Compound& c : groups)
      if ((int64_t)c.at.size() > kPlainSumMax && c.at.size() <= kMaxLanes)
        out.push_back(std::move(c));
    return out;
  }

  // Appends to `key` what names the value of node `x`: its ops, the
  // outcomes and the numbers of its leaves. False when a leaf has no
  // number.
  bool lane_name(ValueId x, std::vector<int64_t>& key) {
    const std::optional<Op> op_opt = def(x);
    if (!op_opt) return false;
    const Op op = *op_opt;
    int64_t w = 1;
    if (density_node(op, &w)) {
      const KernelSite& s = m_.sites[op.aux];
      key.insert(key.end(), {-2, (int64_t)s.idata.size()});
      key.insert(key.end(), s.idata.begin(), s.idata.end());
    } else {
      key.insert(key.end(), {-3, (int64_t)op.kind, op.sub, op.aux});
    }
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId c = m_.in(op, k);
      if (!(op.kind == OpKind::CallKernel) && is_node(c)) {
        if (!lane_name(c, key)) return false;
        continue;
      }
      const uint32_t v = number(c);
      if (v == kNone) return false;
      key.push_back(v);
    }
    return true;
  }

  int rewrite(const Compound& c, Splice& splice) {
    // Lanes that compute equal terms (ch12_m12_4's repeated lanes, or
    // multi_occupancy's J copies of one site's term): each distinct term
    // once, times its count, when at most half the lanes are distinct.
    std::vector<ValueId> roots = c.roots;
    std::vector<double> counts;
    {
      std::map<std::vector<int64_t>, size_t> seen;
      std::vector<ValueId> reps;
      std::vector<int64_t> key;
      bool named = true;
      for (size_t k = 0; named && k < c.roots.size(); ++k) {
        key.clear();
        named = lane_name(c.roots[k], key);
        const auto it = seen.emplace(key, reps.size());
        if (it.second) {
          reps.push_back(c.roots[k]);
          counts.push_back(0.0);
        }
        counts[it.first->second] += 1.0;
      }
      if (named && reps.size() * 2 <= c.roots.size()) {
        // Leave heavily repeated compound terms to pass_cse +
        // pass_split_target_sums so duplicate terms stay scalar (and avoid
        // emitting a vector kElementwiseBit + pairwise_sum call for a small
        // deduplicated set).
        if (trace_)
          ::stanli::emit_diagnosticf(
              "reroll: compound term x%zu (%zu distinct) left to CSE",
              c.roots.size(), reps.size());
        return 0;
      }
      counts.clear();
    }
    const Pending p = start();
    const Lanes l = node_lanes(roots);
    if (!l.v.valid() || (l.invariant && counts.empty())) {
      b_.rollback(p.mark);
      return 0;
    }
    // Small w==1 compound runs: skip when there are too few vector elementwise
    // ops to amortize gather/reduce overhead, or when an outcome-dependent
    // lgamma density repeats outcomes enough for scalar CSE to collapse them.
    if (c.roots.size() <= kRerollCost.small_compound_max_lanes) {
      std::vector<int64_t> skey;
      std::vector<size_t> sown;
      int dens = 0;
      bool wide = false;
      shape(c.roots[0], skey, sown, &dens, &wide);
      bool multi_elem = false;
      bool outcome_cse = false;
      int64_t lane_bytes = 0;
      for (size_t q : sown) {
        const Op op = m_.op(body_ops_[q]);
        lane_bytes += estimated_op_bytes(m_, op);
        int64_t w = 1;
        if (density_node(op, &w)) {
          if (w > 1) multi_elem = true;
          if (!outcome_cse && has_outcome_lgamma(m_.sites[op.aux].opcode)) {
            std::vector<int32_t> uniq_y;
            for (ValueId r : c.roots) {
              std::vector<int64_t> rk;
              std::vector<size_t> ro;
              int rd = 0;
              bool rw = false;
              shape(r, rk, ro, &rd, &rw);
              for (size_t rq : ro) {
                const Op rop = m_.op(body_ops_[rq]);
                if (rop.kind == OpKind::CallKernel &&
                    m_.sites[rop.aux].opcode == m_.sites[op.aux].opcode &&
                    !m_.sites[rop.aux].idata.empty()) {
                  uniq_y.push_back(m_.sites[rop.aux].idata[0]);
                }
              }
            }
            std::sort(uniq_y.begin(), uniq_y.end());
            uniq_y.erase(std::unique(uniq_y.begin(), uniq_y.end()),
                         uniq_y.end());
            if (uniq_y.size() * 2 <= c.roots.size()) outcome_cse = true;
          }
        }
      }
      const int64_t unrolled_bytes =
          static_cast<int64_t>(c.roots.size()) * lane_bytes;
      const bool over_unroll_budget =
          unrolled_bytes > kRerollCost.small_compound_unroll_bytes;
      if (!multi_elem && !over_unroll_budget &&
          (vector_ops_ < kRerollCost.small_compound_min_vec_ops ||
           outcome_cse)) {
        b_.rollback(p.mark);
        if (outcome_cse && !multi_elem &&
            vector_ops_ >= kRerollCost.small_compound_min_vec_ops) {
          if (rewrite_heavy_additive_tail(c, splice)) return 1;
        }
        if (trace_)
          ::stanli::emit_diagnosticf(
              "reroll: compound term x%zu skipped (vector_ops=%d "
              "outcome_cse=%d est_bytes=%lld)",
              c.roots.size(), vector_ops_, (int)outcome_cse,
              (long long)unrolled_bytes);
        return 0;
      }
    }
    ValueId terms = l.v;
    if (!counts.empty()) {
      const ValueId k =
          counts.size() == 1 ? b_.constant(counts[0]) : b_.constant_vec(counts);
      terms = b_.binary(BinaryOp::Mul, terms, k);
    }
    const ValueId lp =
        m_.type(terms).size() == 1
            ? terms
            : b_.reduce(ReduceOp::Sum, terms, SumGrouping::Pairwise);
    rr_emit_target_add(lp, m_.op(body_ops_[c.at.back()]).flags);
    finish(p, c.at.back(), splice);
    std::vector<int64_t> key;
    std::vector<size_t> own;
    for (size_t k = 0; k < c.at.size(); ++k) {
      splice.mark_gone(c.at[k]);
      int densities = 0;
      bool wide = false;
      key.clear();
      own.clear();
      shape(c.roots[k], key, own, &densities, &wide);
      for (size_t q : own) splice.mark_gone(q);
    }
    if (trace_)
      ::stanli::emit_diagnosticf(
          "reroll: compound term x%zu leaves=%d gathers=%d "
          "vector_ops=%d",
          c.at.size(), leaves_, gathers_, vector_ops_);
    return 1;
  }

  // When an outcome-CSE'd compound term is skipped to keep repeated integer-
  // outcome lgamma density calls scalar (e.g. hurdle_neg_binomial:
  // bernoulli + neg_binomial_2 - log1m((phi / (mu + phi))^phi)), split off a
  // density-free heavy additive tail at the root Add/Sub, evaluate only that
  // tail as one vector op sequence, and recombine each lane's scalar `kept`
  // with `extract(tail_vec, i)` in the original TargetAdd order to preserve
  // lane-local cancellation.
  [[gnu::noinline, gnu::cold]] bool rewrite_heavy_additive_tail(
      const Compound& c, Splice& splice) {
    // Only move the TargetAdds to c.at.back() when no other TargetAdd sits
    // between c.at.front() and c.at.back().
    size_t seen = 0;
    for (size_t p = c.at.front(); p <= c.at.back(); ++p) {
      if (seen < c.at.size() && p == c.at[seen]) {
        ++seen;
      } else if (m_.op(body_ops_[p]).kind == OpKind::TargetAdd) {
        return false;
      }
    }
    if (seen != c.at.size()) return false;
    const Op r0 = *def(c.roots[0]);
    if (r0.kind != OpKind::Binary || r0.law != 0 || r0.flags != 0 ||
        r0.n_in != 2)
      return false;
    const BinaryOp rop = static_cast<BinaryOp>(r0.sub);
    if (rop != BinaryOp::Add && rop != BinaryOp::Sub) return false;
    // Try each side as the density-free tail (Sub only supports rhs tail).
    int tail_side = -1;
    std::vector<int64_t> tk;
    std::vector<size_t> to;
    for (int side = 1; side >= 0; --side) {
      if (rop == BinaryOp::Sub && side == 0) continue;
      const ValueId cand = m_.in(r0, side);
      if (!is_node(cand)) continue;
      tk.clear();
      to.clear();
      int tdens = 0;
      bool twide = false;
      shape(cand, tk, to, &tdens, &twide);
      if (tdens != 0 || twide) continue;
      bool has_heavy = false;
      for (size_t q : to) {
        const Op op = m_.op(body_ops_[q]);
        if (op.kind == OpKind::Unary &&
            (unary_block_flags(static_cast<UnaryOp>(op.sub)) & kBlockHeavy))
          has_heavy = true;
        else if (op.kind == OpKind::Binary &&
                 (binary_block_flags(static_cast<BinaryOp>(op.sub)) &
                  kBlockHeavy))
          has_heavy = true;
      }
      if (!has_heavy) continue;
      const ValueId kept0 = m_.in(r0, 1 - side);
      if (!scalar_f64(kept0)) continue;
      tail_side = side;
      break;
    }
    if (tail_side < 0) return false;
    const int kept_side = 1 - tail_side;
    std::vector<ValueId> tails;
    tails.reserve(c.roots.size());
    for (size_t i = 0; i < c.roots.size(); ++i) {
      if (uses_of(c.roots[i]) != 1) return false;
      const Op ri = *def(c.roots[i]);
      if (ri.kind != OpKind::Binary || ri.sub != r0.sub || ri.law != 0 ||
          ri.flags != 0 || ri.n_in != 2)
        return false;
      const ValueId tv = m_.in(ri, tail_side);
      const ValueId kv = m_.in(ri, kept_side);
      if (!is_node(tv) || !scalar_f64(kv)) return false;
      tails.push_back(tv);
    }
    const Pending p = start();
    const Lanes l = node_lanes(tails);
    if (!l.v.valid() || l.invariant || vector_ops_ < 2 ||
        m_.type(l.v).size() != static_cast<int64_t>(c.roots.size())) {
      b_.rollback(p.mark);
      return false;
    }
    // Recombine per lane before TargetAdd so lane-local cancellation (e.g.
    // +inf - inf) and exact TargetAdd summation order are preserved.
    std::vector<ValueId> ins2(2);
    for (size_t i = 0; i < c.roots.size(); ++i) {
      const ValueId kv = m_.in(*def(c.roots[i]), kept_side);
      ins2[0] = l.v;
      ins2[1] = b_.constant_i32(static_cast<int32_t>(i));
      Type et = Type::scalar();
      et.flags = static_cast<uint8_t>(m_.type(l.v).flags & kStaticVar);
      const ValueId tv = b_.emit1(OpKind::Extract, 0, ins2, et, 0, 0, 0);
      ins2[tail_side] = tv;
      ins2[kept_side] = kv;
      Type bt = Type::scalar();
      bt.flags = static_cast<uint8_t>((m_.type(kv).flags | m_.type(tv).flags) &
                                      kStaticVar);
      const ValueId combined =
          b_.emit1(OpKind::Binary, r0.sub, ins2, bt, 0, 0, 0);
      rr_emit_target_add(combined, m_.op(body_ops_[c.at[i]]).flags);
    }
    finish(p, c.at.back(), splice);
    for (size_t i = 0; i < c.roots.size(); ++i) {
      splice.mark_gone(c.at[i]);
      const int32_t dp = def_pos_of(c.roots[i]);
      if (dp >= 0) splice.mark_gone(static_cast<size_t>(dp));
      int td = 0;
      bool tw = false;
      tk.clear();
      to.clear();
      shape(tails[i], tk, to, &td, &tw);
      for (size_t q : to) splice.mark_gone(q);
    }
    if (trace_)
      ::stanli::emit_diagnosticf(
          "reroll: heavy additive tail x%zu leaves=%d gathers=%d vector_ops=%d "
          "side=%d",
          c.at.size(), leaves_, gathers_, vector_ops_, tail_side);
    return true;
  }

  // One vector (or one shared scalar) for the node column `xs`.
  Lanes node_lanes(const std::vector<ValueId>& xs) {
    const size_t n = xs.size();
    const Op first = *def(xs[0]);  // a copy: emitting may move m_.ops
    int64_t w = 1;
    if (density_node(first, &w)) return density_lanes(xs, w);
    std::vector<Lanes> args;
    bool all_invariant = true;
    for (int k = 0; k < first.n_in; ++k) {
      std::vector<ValueId> col(n);
      for (size_t l = 0; l < n; ++l) col[l] = m_.in(*def(xs[l]), k);
      const Lanes a = is_node(col[0]) ? node_lanes(col) : lanes(col, 0);
      if (!a.v.valid()) return Lanes{};
      all_invariant = all_invariant && a.invariant;
      args.push_back(a);
    }
    std::vector<ValueId> ins;
    uint8_t flags = 0;
    for (const Lanes& a : args) {
      ValueId v = a.v;
      if (!all_invariant && a.invariant && first.kind != OpKind::Binary)
        v = b_.broadcast(v, vec_type((int64_t)n, m_.type(v).flags));
      flags |= m_.type(v).flags;
      ins.push_back(v);
    }
    if (all_invariant) {
      // The same op of the same values in every lane.
      Type t = Type::scalar();
      t.flags = (uint8_t)(flags & kStaticVar);
      return Lanes{b_.emit1(first.kind, first.sub, ins, t, first.aux, first.law,
                            first.flags),
                   true};
    }
    ++vector_ops_;
    return Lanes{
        b_.emit1(first.kind, first.sub, ins, vec_type((int64_t)n, flags),
                 first.aux, first.law, first.flags),
        false};
  }

  // The w-element arguments `xs` of the lanes, concatenated: the elements
  // that every lane's gather of one container reads, or the lanes' values.
  ValueId wide_lanes(const std::vector<ValueId>& xs, int64_t w, int depth = 0) {
    uint8_t sv = 0;
    for (ValueId x : xs) {
      const Type& t = m_.type(x);
      if (t.elem != Elem::F64 || t.size() != w) return ValueId{};
      sv |= (uint8_t)(t.flags & kStaticVar);
    }
    // A gather takes its source's kStaticVar; the lanes' values had theirs.
    const ValueId v = wide_values(xs, w, depth);
    if (v.valid()) m_.types[v.v].flags |= sv;
    return v;
  }

  // Each lane's scalar of `a`, once for each of its w elements.
  ValueId repeat(const Lanes& a, size_t n, int64_t w) {
    if (a.invariant || w == 1) return a.v;
    return rows_of(n).spread(a.v, w, true);
  }

  ValueId wide_values(const std::vector<ValueId>& xs, int64_t w,
                      int depth = 0) {
    const size_t n = xs.size();
    bool equal = true;
    for (ValueId x : xs) equal = equal && x == xs[0];
    const auto flat = [&](ValueId x) {
      const Type& t = m_.type(x);
      return t.rank == 1 ? x : b_.reshape(x, vec_type(t.size(), t.flags));
    };
    if (equal) return rows_of(n).spread(flat(xs[0]), w, false);
    {
      std::vector<double> c;
      bool all = true;
      for (size_t l = 0; all && l < n; ++l) {
        const std::optional<Op> d = def(xs[l]);
        all = d && d->kind == OpKind::Const;
        if (all)
          c.insert(c.end(), m_.pool.begin() + d->aux,
                   m_.pool.begin() + d->aux + w);
      }
      if (all) return b_.constant_vec(c);
    }
    if (const ValueId v = wide_op(xs, w, depth); v.valid()) return v;
    const std::optional<Op> g0 = def(xs[0]);
    if (g0 && g0->kind == OpKind::Gather &&
        (g0->law == 0 || g0->law == kGatherRun) && g0->n_in == 2) {
      const ValueId base = m_.in(*g0, 0);
      const Type bt = m_.type(base);
      bool ok = bt.elem == Elem::F64 && bt.rank == 1;
      std::vector<int32_t> idx;
      for (size_t l = 0; ok && l < n; ++l) {
        const std::optional<Op> g = def(xs[l]);
        ok = g && g->kind == OpKind::Gather &&
             (g->law == 0 || g->law == kGatherRun) && g->n_in == 2 &&
             m_.in(*g, 0) == base;
        const bool is_run = ok && (g->law & kGatherRun) != 0;
        const std::optional<Op> c = ok ? def(m_.in(*g, 1)) : std::nullopt;
        ok = ok && c && c->kind == OpKind::Const &&
             m_.type(m_.in(*g, 1)).size() == (is_run ? 1 : w);
        for (int64_t j = 0; ok && j < w; ++j) {
          const double i = is_run ? m_.pool[c->aux] + (double)j
                                  : m_.pool[c->aux + (uint32_t)j];
          ok = i >= 0 && i < (double)bt.size() && i == (double)(int32_t)i;
          idx.push_back((int32_t)i);
        }
      }
      if (ok) {
        ++gathers_;
        return b_.gather(base, b_.constant_ivec(idx));
      }
    }
    ++leaves_;
    std::vector<ValueId> parts;
    for (ValueId x : xs) parts.push_back(flat(x));
    return b_.concat(parts);
  }

  // The lanes' vectors of w elements when every lane computes its own with
  // the same op, read only there: an elementwise op of scalars (each lane's
  // repeated w times) and vectors of w elements, a Concat of such pieces
  // (one Gather of their concatenation), or a call that has a grouped form
  // (rows_site).
  ValueId wide_op(const std::vector<ValueId>& xs, int64_t w, int depth) {
    const size_t n = xs.size();
    const std::optional<Op> f = def(xs[0]);
    if (!f || depth >= kMaxDepth || f->n_out != 1 || f->n_regions != 0)
      return ValueId{};
    const Op first = *f;
    for (ValueId x : xs) {
      const std::optional<Op> op = def(x);
      if (!op || def_pos_of(x) < 0 || uses_of(x) != 1 ||
          op->kind != first.kind || op->sub != first.sub ||
          op->law != first.law || op->flags != first.flags ||
          op->n_in != first.n_in ||
          (op->kind == OpKind::CallKernel ? !same_call(op->aux, first.aux)
                                          : op->aux != first.aux))
        return ValueId{};
      for (int k = 0; k < op->n_in; ++k)
        if (m_.type(m_.in(*op, k)).size() != m_.type(m_.in(first, k)).size())
          return ValueId{};
    }
    const auto column = [&](int k) {
      std::vector<ValueId> col(n);
      for (size_t l = 0; l < n; ++l) col[l] = m_.in(*def(xs[l]), k);
      return col;
    };
    const auto width = [&](int k) { return m_.type(m_.in(first, k)).size(); };
    if (first.kind == OpKind::CallKernel) {
      KernelSite rows;
      if ((KernelCall)first.sub != KernelCall::Forward || first.n_in != 1 ||
          !rows_site(m_.sites[first.aux], (int64_t)n, &rows) ||
          rows.out_len != (int64_t)n * w)
        return ValueId{};
      const ValueId in = wide_lanes(column(0), w, depth + 1);
      if (!in.valid()) return ValueId{};
      // The lanes' calls cannot throw either: dead code removal drops them.
      for (ValueId x : xs) m_.clear_op_flags(def_op_[x.v], kMayThrow);
      return rows_of(n).call(first, std::move(rows), {in},
                             vec_type((int64_t)n * w, static_var({in})));
    }
    if (first.kind == OpKind::Concat) {
      std::vector<ValueId> pieces;
      std::vector<int64_t> widths;
      int64_t total = 0;
      for (int k = 0; k < first.n_in; ++k) {
        pieces.push_back(wide_lanes(column(k), width(k), depth + 1));
        widths.push_back(width(k));
        total += (int64_t)n * width(k);
        if (!pieces.back().valid()) return ValueId{};
      }
      return rows_of(n).concat(pieces, widths,
                               vec_type(total, static_var(pieces)));
    }
    if (!elementwise(first)) return ValueId{};
    std::vector<ValueId> ins;
    uint8_t flags = 0;
    for (int k = 0; k < first.n_in; ++k) {
      ValueId v;
      if (width(k) == 1) {
        const Lanes a = lanes(column(k), depth + 1);
        if (!a.v.valid()) return ValueId{};
        v = repeat(a, n, w);
        // Unary and Ternary take operands of one shape.
        if (a.invariant && first.kind != OpKind::Binary)
          v = b_.broadcast(v, vec_type((int64_t)n * w, m_.type(v).flags));
      } else if (width(k) == w) {
        v = wide_lanes(column(k), w, depth + 1);
      }
      if (!v.valid()) return ValueId{};
      flags |= m_.type(v).flags;
      ins.push_back(v);
    }
    return rows_of(n).elementwise(first, ins, vec_type((int64_t)n * w, flags));
  }

  // A rows run as one call of the rows form: the lanes' outcomes, and their
  // vectors laid end to end.
  bool emit_rows(const Run& run) {
    const size_t n = run.at.size();
    std::vector<ValueId> ys, zs;
    for (size_t p : run.at) {
      const Op call = *def(m_.in(m_.op(body_ops_[p]), 0));
      ys.push_back(m_.in(call, 0));
      zs.push_back(m_.in(call, 1));
    }
    KernelSite rows;
    if (!rows_site(m_.sites[run.site], (int64_t)n, &rows)) return false;
    const Lanes y = lanes(ys, 0);
    const ValueId z = wide_lanes(zs, rows.in_len[1] / (int64_t)n);
    if (!y.v.valid() || !z.valid()) return false;
    const ValueId yv =
        y.invariant
            ? b_.broadcast(y.v, vec_type((int64_t)n, m_.type(y.v).flags))
            : y.v;
    const Op call0 = *def(m_.in(m_.op(body_ops_[run.at[0]]), 0));
    Type term = Type::scalar();
    term.flags = static_var({yv, z});
    const ValueId lp = rows_of(n).call(call0, std::move(rows), {yv, z}, term);
    rr_emit_target_add(lp, m_.op(body_ops_[run.at.back()]).flags);
    return true;
  }

  [[gnu::noinline]] ValueId rr_call_kernel1_vec(uint32_t site,
                                                const std::vector<ValueId>& ins,
                                                Type out) {
    uint8_t sv = 0;
    for (ValueId v : ins) sv |= m_.type(v).flags & kStaticVar;
    out.flags = sv;
    return b_.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins, out,
                    site, 0, m_.sites[site].may_throw ? kMayThrow : 0);
  }
  [[gnu::noinline]] ValueId rr_call_kernel1(uint32_t site,
                                            std::initializer_list<ValueId> ins,
                                            Type out) {
    return rr_call_kernel1_vec(site, std::vector<ValueId>(ins), out);
  }
  [[gnu::noinline]] void rr_emit_target_add(ValueId lp, uint8_t flags) {
    b_.emit(OpKind::TargetAdd, 0, {lp}, {}, 0, 0, flags);
  }

  // One vector of the lanes' terms (or one shared scalar term) for the
  // density column `xs`, each lane adding w elements.
  Lanes density_lanes(const std::vector<ValueId>& xs, int64_t w) {
    const size_t n = xs.size();
    std::vector<Op> calls;
    for (ValueId x : xs) calls.push_back(*def(x));
    const KernelSite site0 = m_.sites[calls[0].aux];
    // The same call of equal values in every lane: once.
    bool same = true;
    for (size_t l = 1; same && l < n; ++l) {
      same = m_.sites[calls[l].aux].idata == site0.idata;
      for (int k = 0; same && k < calls[0].n_in; ++k) {
        const uint32_t a = number(m_.in(calls[0], k));
        same = a != kNone && number(m_.in(calls[l], k)) == a;
      }
    }
    if (same) {
      std::vector<ValueId> ins;
      for (int k = 0; k < calls[0].n_in; ++k) ins.push_back(m_.in(calls[0], k));
      const ValueId v =
          rr_call_kernel1_vec(b_.add_site(site0), ins, Type::scalar());
      return Lanes{v, true};
    }
    const int64_t total = (int64_t)n * w;
    if (total > INT32_MAX) return Lanes{};
    std::vector<ValueId> ins;
    std::vector<int64_t> lens;
    for (int k = 0; k < calls[0].n_in; ++k) {
      std::vector<ValueId> col(n);
      for (size_t l = 0; l < n; ++l) col[l] = m_.in(calls[l], k);
      ValueId v;
      if (m_.type(col[0]).size() == 1) {
        const Lanes a = lanes(col, 0);
        if (!a.v.valid()) return Lanes{};
        v = repeat(a, n, w);
      } else {
        v = wide_lanes(col, w);
        if (!v.valid()) return Lanes{};
      }
      ins.push_back(v);
      lens.push_back(m_.type(v).size());
    }
    std::vector<int32_t> idata;
    std::vector<std::vector<std::vector<int32_t>>> outcomes(n);
    for (size_t l = 0; l < n; ++l)
      if (!outcome_groups(m_.sites[calls[l].aux], &outcomes[l])) return Lanes{};
    const size_t n_groups = outcomes[0].size();
    const bool grouped = is_grouped_int_density(site0.opcode);
    for (size_t g = 0; g < n_groups; ++g) {
      if (grouped) idata.push_back((int32_t)total);
      for (size_t l = 0; l < n; ++l) {
        const std::vector<int32_t>& o = outcomes[l][g];
        for (int64_t j = 0; j < w; ++j)
          idata.push_back(o[o.size() == 1 ? 0 : (size_t)j]);
      }
    }
    if (grouped) idata.push_back(0);  // no group broadcasts
    KernelSite s;
    if (!bind_kernel_site(
            site0.opcode,
            (uint8_t)(site0.variant | DensityMode::kElementwiseBit), lens,
            total, std::move(idata), nullptr, &s))
      return Lanes{};
    s.adjoint_mask = site0.adjoint_mask;
    s.unit_seed = false;
    ValueId e = rr_call_kernel1_vec(b_.add_site(std::move(s)), ins,
                                    Type::vec((int32_t)total));
    ++vector_ops_;
    if (w > 1) {
      KernelSite r;
      if (!bind_kernel_site(
              OP_REDUCE_ROWS, (uint8_t)ReduceOp::Sum, {total}, (int64_t)n,
              {(int32_t)w, (int32_t)SumGrouping::InOrder, 0, (int32_t)w, 1},
              nullptr, &r))
        return Lanes{};
      // Activity analysis prunes the pullback where nothing needs it;
      // kStaticVar, the MIR's type, is not set on every active value.
      r.adjoint_mask = 1;
      e = rr_call_kernel1(b_.add_site(std::move(r)), {e},
                          Type::vec((int32_t)n));
    }
    return Lanes{e, false};
  }

  bool emit(const Run& run) {
    const size_t n = run.at.size();
    std::vector<Op> calls;
    for (size_t p : run.at)
      calls.push_back(*def(m_.in(m_.op(body_ops_[p]), 0)));
    const KernelSite& first_site = m_.sites[run.site];
    const uint16_t opcode = first_site.opcode;
    const uint8_t variant = first_site.variant;
    const uint8_t adjoint_mask = first_site.adjoint_mask;
    const std::vector<int32_t> header(first_site.idata.empty()
                                          ? first_site.idata.end()
                                          : first_site.idata.begin() + 1,
                                      first_site.idata.end());
    std::vector<int32_t> idata;
    const bool outcomes =
        has_op_trait(opcode, op_trait::kMergeableIdataDensity);
    if (outcomes) {
      for (const Op& c : calls) idata.push_back(m_.sites[c.aux].idata[0]);
      idata.insert(idata.end(), header.begin(), header.end());
    }
    std::vector<ValueId> ins;
    std::vector<int64_t> lens;
    uint8_t flags = 0;
    for (int k = 0; k < calls[0].n_in; ++k) {
      std::vector<ValueId> col(n);
      for (size_t l = 0; l < n; ++l) col[l] = m_.in(calls[l], k);
      const Lanes a = lanes(col, 0);
      if (!a.v.valid()) return false;
      // A container argument (the cutpoints) must be one value for every
      // lane, not a vector built from the lanes' values.
      if (m_.type(col[0]).size() != 1 && !(a.invariant && a.v == col[0]))
        return false;
      ins.push_back(a.v);
      lens.push_back(m_.type(a.v).size());
      flags |= m_.type(a.v).flags;
    }
    KernelSite s;
    if (!bind_kernel_site(opcode, variant, lens, 1, std::move(idata), nullptr,
                          &s))
      return false;
    s.adjoint_mask = adjoint_mask;
    const uint32_t at = b_.add_site(std::move(s));
    const ValueId lp = rr_call_kernel1_vec(at, ins, Type::scalar());
    m_.types[lp.v].flags = (uint8_t)(flags & kStaticVar);
    const uint8_t last_flags = m_.op(body_ops_[run.at.back()]).flags;
    rr_emit_target_add(lp, last_flags);
    return true;
  }

  Module& m_;
  uint32_t fn_;
  RegionId body_;
  Builder b_;
  bool trace_ = false;
  std::vector<OpId> body_ops_;
  std::vector<OpId> def_op_;
  std::vector<int32_t> def_pos_;
  std::vector<uint32_t> uses_;
  // The body position of the Insert that stores into each value.
  std::vector<int32_t> consumer_;
  static constexpr uint32_t kUnset = kNone - 1;
  std::vector<uint32_t> numbers_;
  std::map<std::vector<int64_t>, uint32_t> names_;
  std::map<std::pair<uint32_t, std::vector<int32_t>>, ValueId> gather_memo_;
  std::map<std::vector<uint32_t>, Lanes> memo_;
  int leaves_ = 0, gathers_ = 0, vector_ops_ = 0;
};

}  // namespace

int pass_reroll_densities(Module& m, uint32_t fn_idx) {
  if (!m.functions[fn_idx].body.valid()) return 0;
  Reroller r(m, fn_idx);
  const int runs = r.run();
  if (runs) pass_dce_and_cleanup(m, fn_idx);
  return runs;
}

}  // namespace ir
}  // namespace stanli
