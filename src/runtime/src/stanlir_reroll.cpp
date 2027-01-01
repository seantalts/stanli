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
using std::vector;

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
    const auto phase = [&](auto&& items, bool reindex) {
      Splice splice;
      for (const auto& item : items) done += rewrite(item, splice);
      if (splice.any_gone) {
        apply(splice);
        if (reindex) index();
      }
    };
    phase(find_chains(), true);
    phase(find_runs(), true);
    phase(find_compounds(), false);
    return done;
  }

 private:
  struct Run {
    vector<size_t> at;  // body positions of the TargetAdds
    uint32_t site = 0;  // the first lane's site
    bool rows = false;  // the lanes of a call that has a rows form
  };
  struct Lanes {
    ValueId v;
    bool invariant = false;  // v is one scalar that every lane reads
  };
  // A chain of Inserts that stores one scalar into distinct elements of a
  // container, each Insert the only reader of the one before.
  struct Chain {
    ValueId init;
    vector<size_t> at;        // body positions of the Inserts
    vector<int32_t> indices;  // flat index written by each Insert
    vector<ValueId> vals;     // stored values, in chain order
    int64_t container_len = 0;
    bool full = false;
  };
  // The lanes of one compound term shape (find_compounds): the body
  // positions of their TargetAdds and the terms that the TargetAdds read.
  struct Compound {
    vector<size_t> at;
    vector<ValueId> roots;
  };
  // New ops by the body position that they go before, and the body
  // positions that go.
  struct Splice {
    vector<vector<OpId>> before;
    vector<uint8_t> gone;
    bool any_gone = false;
    void mark_gone(size_t p) {
      if (p >= gone.size()) gone.resize(p + 1, 0);
      gone[p] = 1;
      any_gone = true;
    }
  };

  static bool valid_run_len(size_t n) {
    return (int64_t)n > kPlainSumMax && n <= kMaxLanes;
  }
  static bool all_same(const vector<ValueId>& xs) {
    for (ValueId x : xs)
      if (x != xs[0]) return false;
    return true;
  }
  static bool is_const_gather_op(const Op& op) {
    return op.kind == OpKind::Gather && (op.law == 0 || op.law == kGatherRun) &&
           op.n_in == 2;
  }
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
    vector<OpId>& ops = m_.region(body_).ops;
    if (at >= splice.before.size()) splice.before.resize(at + 1);
    vector<OpId>& slot = splice.before[at];
    slot.insert(slot.end(), ops.begin() + (ptrdiff_t)p.region_ops, ops.end());
    ops.resize(p.region_ops);
    sync_index_sizes();
  }
  void trace_counts(const char* what, size_t n) const {
    if (trace_)
      emit_diagnosticf("reroll: %s x%zu leaves=%d gathers=%d vector_ops=%d",
                       what, n, leaves_, gathers_, vector_ops_);
  }

  void apply(const Splice& splice) {
    vector<OpId> out;
    out.reserve(body_ops_.size());
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      if (p < splice.before.size() && !splice.before[p].empty())
        out.insert(out.end(), splice.before[p].begin(), splice.before[p].end());
      if (p >= splice.gone.size() || !splice.gone[p])
        out.push_back(body_ops_[p]);
    }
    m_.region(body_).ops = std::move(out);
  }

  ValueId body_in0(size_t p) const { return m_.in(m_.op(body_ops_[p]), 0); }
  Op call_at(size_t p) const { return *def(body_in0(p)); }
  ValueId try_const_vec(const vector<ValueId>& xs, int64_t w) {
    vector<double> c;
    c.reserve(xs.size() * (size_t)w);
    for (ValueId x : xs) {
      const std::optional<Op> d = def(x);
      if (!d || d->kind != OpKind::Const || (w == 1 && m_.type(x).size() != 1))
        return ValueId{};
      c.insert(c.end(), m_.pool.begin() + d->aux, m_.pool.begin() + d->aux + w);
    }
    return b_.constant_vec(c);
  }
  ValueId emit_bound_call(uint16_t opcode, uint8_t variant,
                          const vector<int64_t>& lens, int64_t out_len,
                          vector<int32_t> idata, uint8_t adjoint_mask,
                          const vector<ValueId>& ins, Type out) {
    KernelSite s;
    if (!bind_kernel_site(opcode, variant, lens, out_len, std::move(idata),
                          nullptr, &s))
      return ValueId{};
    s.adjoint_mask = adjoint_mask;
    return rr_call_kernel1_vec(b_.add_site(std::move(s)), ins, out);
  }
  struct Shape {
    vector<int64_t> key;
    vector<size_t> own;
    int densities = 0;
    bool wide = false;
  };
  void mark_shape_gone(ValueId root, Shape& sh, Splice& splice) const {
    shape_of(root, sh);
    for (size_t q : sh.own) splice.mark_gone(q);
  }

  ValueId flat_vec(ValueId x) {
    const Type& t = m_.type(x);
    return t.rank == 1 ? x : b_.reshape(x, vec_type(t.size(), t.flags));
  }
  int rewrite(const Run& run, Splice& splice) {
    if (repeats(run)) {
      if (trace_)
        emit_diagnosticf("reroll: %s x%zu left to CSE: few distinct lanes",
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
      if (const int32_t dp = def_pos_of(body_in0(q)); dp >= 0)
        splice.mark_gone((size_t)dp);
    }
    trace_counts(opcode_name(m_.sites[run.site].opcode), run.at.size());
    return 1;
  }

  // Completes a chain or contiguous density-slice rewrite at `at`.
  void finish_chain(const Pending& p, ValueId last, ValueId v, bool invariant,
                    int64_t len, bool whole, ValueId init, int32_t start_idx,
                    size_t at, Splice& splice, const vector<size_t>& gone,
                    const vector<size_t>& dead_outs) {
    Type t = m_.type(last);
    if (invariant) v = bcast_vec(v, len);
    if (whole) {
      if (t.rank != 1) {
        t.flags = (uint8_t)(m_.type(v).flags & kStaticVar);
        v = b_.reshape(v, t);
      }
    } else {
      v = b_.insert_run(init, b_.constant_i32(start_idx), v);
    }
    finish(p, at, splice);
    replace_uses(last, v);
    for (size_t q : gone) splice.mark_gone(q);
    // layout_values gives every value of the module storage, read or not: a
    // removed version keeps one element, not the container.
    for (size_t q : dead_outs) {
      Type& dead_t = m_.types[m_.out(m_.op(body_ops_[q])).v];
      dead_t = Type::scalar(dead_t.elem);
    }
  }

  int rewrite_density_slices(const Chain& chain, Splice& splice) {
    const size_t m = chain.at.size();
    vector<Shape> shapes(m);
    for (size_t k = 0; k < m; ++k)
      if (is_node(chain.vals[k])) shape_of(chain.vals[k], shapes[k]);
    int rewritten = 0;
    vector<uint8_t> slice_ops(body_ops_.size(), 0);
    vector<size_t> slice_keys;
    const auto mark_slice = [&](size_t pos) {
      if (pos >= slice_ops.size()) slice_ops.resize(pos + 1, 0);
      if (!slice_ops[pos]) slice_ops[pos] = 1, slice_keys.push_back(pos);
    };
    for (size_t lo = 0, hi; lo < m; lo = hi) {
      hi = lo + 1;
      if (shapes[lo].densities == 0) continue;
      while (hi < m && shapes[hi].densities > 0 &&
             shapes[hi].key == shapes[lo].key)
        ++hi;
      const size_t len = hi - lo;
      if ((int64_t)len <= kPlainSumMax) continue;
      vector<std::pair<int32_t, size_t>> order;
      order.reserve(len);
      for (size_t j = lo; j < hi; ++j) order.emplace_back(chain.indices[j], j);
      std::sort(order.begin(), order.end());
      bool contiguous = true;
      for (size_t r = 0; contiguous && r < len; ++r)
        contiguous = order[r].first == order[0].first + (int32_t)r;
      if (!contiguous) continue;
      for (size_t sk : slice_keys) slice_ops[sk] = 0;
      slice_keys.clear();
      size_t min_pos = chain.at[lo];
      const size_t max_pos = chain.at[hi - 1];
      vector<size_t> dead_outs;
      dead_outs.reserve(len);
      for (size_t j = lo; j < hi; ++j) {
        dead_outs.push_back(chain.at[j]);
        mark_slice(chain.at[j]);
        min_pos = std::min(min_pos, chain.at[j]);
        for (size_t q : shapes[j].own) {
          mark_slice(q);
          min_pos = std::min(min_pos, q);
        }
      }
      bool quiet = true;
      for (size_t p = min_pos; quiet && p < max_pos; ++p)
        quiet =
            (p < slice_ops.size() && slice_ops[p]) || !barrier(body_ops_[p]);
      if (!quiet) continue;
      vector<ValueId> ordered_vals(len);
      for (size_t r = 0; r < len; ++r)
        ordered_vals[r] = chain.vals[order[r].second];
      const Pending p = start();
      const Lanes l = node_lanes(ordered_vals);
      if (!l.v.valid()) {
        b_.rollback(p.mark);
        continue;
      }
      finish_chain(p, m_.out(m_.op(body_ops_[max_pos])), l.v, l.invariant,
                   (int64_t)len, (int64_t)len == chain.container_len,
                   body_in0(chain.at[lo]), order[0].first, max_pos, splice,
                   slice_keys, dead_outs);
      trace_counts("density insert chain", len);
      ++rewritten;
    }
    return rewritten;
  }

  int rewrite(const Chain& chain, Splice& splice) {
    if (const int n = rewrite_density_slices(chain, splice); n > 0) return n;
    if (!chain.full) return 0;
    vector<ValueId> by_index((size_t)chain.container_len);
    for (size_t k = 0; k < chain.at.size(); ++k)
      by_index[(size_t)chain.indices[k]] = chain.vals[k];
    const Pending p = start();
    const Lanes l = lanes(by_index, 0);
    if (!l.v.valid()) {
      b_.rollback(p.mark);
      return 0;
    }
    finish_chain(p, m_.out(m_.op(body_ops_[chain.at.back()])), l.v, l.invariant,
                 (int64_t)by_index.size(), true, ValueId{}, 0, chain.at.back(),
                 splice, chain.at, chain.at);
    trace_counts("insert chain", chain.at.size());
    return 1;
  }

  // Whether a run's lanes compute few distinct
  // terms: the same outcome and equal arguments (by value numbering) in
  // most lanes. pass_cse then merges the equal calls, and
  // pass_split_target_sums adds each distinct term once, times its count,
  // which costs far less than a vector call that evaluates every lane
  // (ch12_m12_4: 9,930 lanes of 7 terms).
  bool repeats(const Run& run) {
    std::set<vector<int64_t>> distinct;
    vector<int64_t> key;
    for (size_t q : run.at) {
      const Op call = call_at(q);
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
    return !t.is_dyn() && t.elem == Elem::F64 && (t.rank == 1 || t.rank == 2);
  }

  vector<Chain> find_chains() const {
    vector<Chain> chains;
    const auto insert_at = [&](size_t p) {
      const Op op = m_.op(body_ops_[p]);
      return op.kind == OpKind::Insert && !(op.law & kInsertRun) &&
             !op_tree_has_dyn(m_, op, reg_dyn_) && op.n_out == 1 &&
             indexable(m_.type(m_.in(op, 0))) &&
             op.n_in == 2 + m_.type(m_.in(op, 0)).rank;
    };
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      if (!insert_at(p)) continue;
      // A chain starts at an Insert whose container no chain Insert made.
      const ValueId init = body_in0(p);
      const int32_t prev = def_pos_of(init);
      if (prev >= 0 && insert_at((size_t)prev) && uses_of(init) == 1) continue;
      Chain c;
      c.init = init;
      const Type bt = m_.type(c.init);
      const int64_t n = bt.size();
      c.container_len = n;
      vector<uint8_t> seen((size_t)n, 0);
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
      if (!ok || !valid_run_len(c.at.size())) continue;
      c.full = (int64_t)c.at.size() == n;
      chains.push_back(std::move(c));
    }
    return chains;
  }

  void index() {
    body_ops_ = m_.region(body_).ops;
    reg_dyn_ = compute_region_has_dyn(m_, body_);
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
  template <class T>
  static T table_at(const vector<T>& tbl, ValueId v, T def_val) {
    return v.v < tbl.size() ? tbl[v.v] : def_val;
  }
  int32_t def_pos_of(ValueId v) const { return table_at(def_pos_, v, -1); }
  uint32_t uses_of(ValueId v) const { return table_at(uses_, v, 0u); }
  int32_t consumer_of(ValueId v) const { return table_at(consumer_, v, -1); }

  bool scalar_f64(ValueId v) const {
    const Type& t = m_.type(v);
    return !t.is_dyn() && t.size() == 1 && t.elem == Elem::F64;
  }

  // Validates a Forward CallKernel with 1 output against mergeable density
  // traits; returns its KernelSite or nullptr.
  const KernelSite* mergeable_density_site(const Op& op, bool no_effect) const {
    if (op.kind != OpKind::CallKernel ||
        op.sub != (uint16_t)KernelCall::Forward || op.n_out != 1 ||
        (no_effect && (op.flags & kEffect)))
      return nullptr;
    const KernelSite& s = m_.sites[op.aux];
    if (!has_op_trait(s.opcode, op_trait::kMergeableAnyDensity) || s.udata ||
        s.stateful || DensityMode::of(s.variant).elementwise)
      return nullptr;
    return &s;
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
        call.sub != (uint16_t)KernelCall::Forward || call.n_out != 1 ||
        op_tree_has_dyn(m_, ta, reg_dyn_) ||
        op_tree_has_dyn(m_, call, reg_dyn_))
      return false;
    const KernelSite& s = m_.sites[call.aux];
    *site = call.aux;
    KernelSite r;
    *rows = !(call.flags & kEffect) && rows_site(s, 1, &r) && r.out_len == 1;
    if (*rows) return true;
    if (!mergeable_density_site(call, false) ||
        is_grouped_int_density(s.opcode))
      return false;
    const size_t header = (size_t)outcome_idata_header(s.opcode);
    const bool outcomes =
        has_op_trait(s.opcode, op_trait::kMergeableIdataDensity);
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
    const KernelSite &x = m_.sites[a], &y = m_.sites[b];
    if (x.opcode != y.opcode || x.variant != y.variant || x.n_in != y.n_in ||
        x.adjoint_mask != y.adjoint_mask || x.idata.size() != y.idata.size())
      return false;
    return x.idata.empty() ||
           std::equal(x.idata.begin() + 1, x.idata.end(), y.idata.begin() + 1);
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
  vector<int64_t> depths() const {
    vector<int64_t> depth(body_ops_.size(), 0);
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

  vector<Run> find_runs() const {
    const vector<int64_t> depth = depths();
    vector<Run> runs;
    Run cur;
    int64_t cur_depth = 0;
    const auto keep = [&](const Run& r) {
      if (valid_run_len(r.at.size())) runs.push_back(r);
    };
    const auto close = [&] {
      keep(cur);
      cur = Run{};
    };
    // The open runs of calls with a rows form, by call shape and depth.
    std::map<vector<int64_t>, Run> open;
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
            vector<int64_t> key{depth[(size_t)def_pos_of(m_.in(op, 0))],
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
    return *x = m_.pool[op->aux], true;
  }

  Type vec_type(int64_t n, uint8_t flags) const {
    Type t = Type::vec((int32_t)n);
    t.flags = (uint8_t)(flags & kStaticVar);
    return t;
  }
  ValueId bcast_vec(ValueId v, int64_t n) {
    return b_.broadcast(v, vec_type(n, m_.type(v).flags));
  }
  Type scalar_type(uint8_t flags = 0) const {
    Type t = Type::scalar();
    t.flags = (uint8_t)(flags & kStaticVar);
    return t;
  }
  // Unpacks a Gather of law 0 or kGatherRun whose index operand is a Const of
  // length (is_run ? 1 : expected_len).
  bool decode_const_gather(ValueId x, ValueId* base, bool* is_run,
                           uint32_t* pool_off, int64_t expected_len) const {
    const std::optional<Op> g = def(x);
    if (!g || !is_const_gather_op(*g)) return false;
    const std::optional<Op> c = def(m_.in(*g, 1));
    const bool run = (g->law & kGatherRun) != 0;
    if (!c || c->kind != OpKind::Const ||
        m_.type(m_.in(*g, 1)).size() != (run ? 1 : expected_len))
      return false;
    *base = m_.in(*g, 0);
    *is_run = run;
    *pool_off = c->aux;
    return true;
  }
  // Maps `n` constant indices through a decoded Gather (or 0..n-1 when `idx`
  // is null), bounds-checking against `lim` and appending to `out`.
  bool append_gather_indices(bool is_run, uint32_t off, const int32_t* idx,
                             int64_t n, double lim,
                             vector<int32_t>* out) const {
    for (int64_t j = 0; j < n; ++j) {
      const int32_t k = idx ? idx[j] : (int32_t)j;
      const double v =
          is_run ? m_.pool[off] + (double)k : m_.pool[off + (uint32_t)k];
      if (!(v >= 0 && v < lim) || (idx ? false : v != (double)(int32_t)v))
        return false;
      out->push_back((int32_t)v);
    }
    return true;
  }
  uint8_t static_var(const vector<ValueId>& xs) const {
    uint8_t f = 0;
    for (ValueId x : xs) f |= (uint8_t)(m_.type(x).flags & kStaticVar);
    return f;
  }
  // Checks that every lane in xs is a single-use body op matching `first`
  // (ignoring site id for CallKernel when same_call holds, if `allow_call`).
  bool lanes_match_op(const vector<ValueId>& xs, const Op& first,
                      bool allow_call) const {
    if (op_tree_has_dyn(m_, first, reg_dyn_)) return false;
    for (ValueId x : xs) {
      const std::optional<Op> op = def(x);
      if (!op || def_pos_of(x) < 0 || uses_of(x) != 1 ||
          op_tree_has_dyn(m_, *op, reg_dyn_) || op->kind != first.kind ||
          op->sub != first.sub || op->law != first.law ||
          op->flags != first.flags || op->n_in != first.n_in ||
          (allow_call && op->kind == OpKind::CallKernel
               ? !same_call(op->aux, first.aux)
               : op->aux != first.aux))
        return false;
      for (int k = 0; k < op->n_in; ++k)
        if (m_.type(m_.in(*op, k)).size() != m_.type(m_.in(first, k)).size())
          return false;
    }
    return true;
  }
  // Appends the constant indices of a Gather (law 0 or kGatherRun) reading
  // `base` over `w` consecutive elements starting at 0; false otherwise.
  bool gather_const_indices(ValueId x, ValueId base, int64_t w,
                            vector<int32_t>* out) const {
    ValueId src;
    bool is_run = false;
    uint32_t off = 0;
    if (!decode_const_gather(x, &src, &is_run, &off, w) || src != base)
      return false;
    return append_gather_indices(is_run, off, nullptr, w,
                                 (double)m_.type(base).size(), out);
  }
  // Emits `op` over lane-vectors `args`, broadcasting invariant operands for
  // non-Binary ops (which require matching shapes).
  Lanes emit_lane_op(const Op& op, const vector<Lanes>& args, size_t n,
                     bool all_invariant, ValueId reuse_if_inv) {
    if (all_invariant && reuse_if_inv.valid()) return Lanes{reuse_if_inv, true};
    vector<ValueId> ins;
    ins.reserve(args.size());
    uint8_t flags = 0;
    for (const Lanes& a : args) {
      ValueId v = a.v;
      if (!all_invariant && a.invariant && op.kind != OpKind::Binary)
        v = bcast_vec(v, (int64_t)n);
      flags |= m_.type(v).flags;
      ins.push_back(v);
    }
    if (all_invariant)
      return Lanes{b_.emit1(op.kind, op.sub, ins, scalar_type(flags), op.aux,
                            op.law, op.flags),
                   true};
    ++vector_ops_;
    return Lanes{b_.emit1(op.kind, op.sub, ins, vec_type((int64_t)n, flags),
                          op.aux, op.law, op.flags),
                 false};
  }
  // Collects operand k of every op in `ops`.
  vector<ValueId> col_of(const vector<Op>& ops, int k) const {
    vector<ValueId> col(ops.size());
    for (size_t l = 0; l < ops.size(); ++l) col[l] = m_.in(ops[l], k);
    return col;
  }
  vector<ValueId> op_column(const vector<ValueId>& xs, int k) const {
    vector<ValueId> col(xs.size());
    for (size_t l = 0; l < xs.size(); ++l) col[l] = m_.in(*def(xs[l]), k);
    return col;
  }
  // The rows of n lanes, emitted in the current region (RowEmitter).
  RowEmitter rows_of(size_t n) {
    return RowEmitter{
        m_, (int64_t)n,
        [this](OpKind kind, uint16_t sub, const vector<ValueId>& ins, Type t,
               uint32_t aux, uint8_t law, uint8_t flags) {
          ++(kind == OpKind::Gather ? gathers_ : vector_ops_);
          return b_.emit1(kind, sub, ins, t, aux, law, flags);
        },
        [this](const vector<int32_t>& idx) { return b_.constant_ivec(idx); }};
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
    vector<int64_t> key{(int64_t)t.elem, t.rank,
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
        case OpKind::DynAlloc:
        case OpKind::DynView:
        case OpKind::DynDim:
        case OpKind::DynLoad:
        case OpKind::DynStore:
        case OpKind::DynGather:
        case OpKind::DynScatterAdd:
        case OpKind::DynScatterAssign:
        case OpKind::DynMaterialize:
        case OpKind::DynNarrowToStatic:
        case OpKind::CallUdf:
        case OpKind::Count_:
          itself();
          break;
      }
    }
    const auto it = names_.emplace(std::move(key), (uint32_t)names_.size());
    return numbers_[v.v] = it.first->second;
  }

  Lanes leaf(const vector<ValueId>& xs) {
    ++leaves_;
    // Lanes that compute few distinct values: each once, then a gather.
    // Flat vector for <= 32 distinct keys, promoting to dense vector beyond.
    static constexpr size_t kSmallRepCap = 32;
    vector<std::pair<uint32_t, int32_t>> rep_small;
    vector<int32_t> rep_dense;
    bool rep_is_dense = false;
    vector<ValueId> reps;
    vector<int32_t> which;
    auto rep_slot = [&](uint32_t k, ValueId x) -> int32_t {
      if (!rep_is_dense) {
        for (const auto& kv : rep_small)
          if (kv.first == k) return kv.second;
      } else if (k < rep_dense.size() && rep_dense[k] >= 0) {
        return rep_dense[k];
      }
      const int32_t slot = (int32_t)reps.size();
      reps.push_back(x);
      if (!rep_is_dense && rep_small.size() < kSmallRepCap) {
        rep_small.emplace_back(k, slot);
        return slot;
      }
      if (!rep_is_dense) {
        uint32_t max_k = k;
        for (const auto& kv : rep_small) max_k = std::max(max_k, kv.first);
        rep_dense.assign((size_t)max_k + 1, -1);
        for (const auto& kv : rep_small) rep_dense[kv.first] = kv.second;
        rep_small.clear();
        rep_is_dense = true;
      } else if (k >= rep_dense.size()) {
        rep_dense.resize((size_t)k + 1, -1);
      }
      return rep_dense[k] = slot;
    };
    for (ValueId x : xs) {
      const uint32_t k = number(x);
      if (k == kNone) break;
      which.push_back(rep_slot(k, x));
    }
    if (which.size() == xs.size() && reps.size() * 2 <= xs.size()) {
      if (reps.size() == 1) return Lanes{reps[0], true};
      return Lanes{b_.gather(b_.concat(reps), b_.constant_ivec(which)), false};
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
    return *i = (int32_t)j, true;
  }

  // The lanes' elements of one container, when every lane reads one
  // element of it at a constant index.
  bool extract_lanes(const vector<ValueId>& xs, Lanes* out) {
    ValueId base, b;
    int32_t i;
    if (!element_of(xs[0], &base, &i)) return false;
    vector<int32_t> idx;
    idx.reserve(xs.size());
    for (ValueId x : xs) {
      if (!element_of(x, &b, &i) || b != base) return false;
      idx.push_back(i);
    }
    const int64_t n = (int64_t)idx.size();
    bool same = true;
    for (int64_t k = 1; k < n; ++k) same &= idx[(size_t)k] == idx[0];
    if (same) return *out = Lanes{xs[0], true}, true;
    ++gathers_;
    // A gather of a gather by constant indices reads the first gather's
    // source once.
    ValueId src;
    bool is_run = false;
    uint32_t off = 0;
    if (decode_const_gather(base, &src, &is_run, &off, m_.type(base).size()) &&
        m_.type(src).elem == Elem::F64) {
      vector<int32_t> composed;
      if (append_gather_indices(is_run, off, idx.data(), n,
                                (double)m_.type(src).size(), &composed)) {
        base = src;
        idx = std::move(composed);
      }
    }
    const Type st = m_.type(base);
    bool run = true;
    for (int64_t k = 1; k < n; ++k) run &= idx[(size_t)k] == idx[0] + k;
    if (run && idx[0] == 0 && st.rank == 1 && st.dims[0] == n)
      return *out = Lanes{base, false}, true;
    if (const auto hit = gather_memo_.find({base.v, idx});
        hit != gather_memo_.end())
      return *out = Lanes{hit->second, false}, true;
    const ValueId v =
        (run && st.rank == 1)
            ? b_.gather_run(base, b_.constant_i32(idx[0]), (int32_t)n)
            : b_.gather(flat_vec(base), b_.constant_ivec(idx));
    gather_memo_.emplace(std::make_pair(base.v, idx), v);
    return *out = Lanes{v, false}, true;
  }

  // One vector (or one shared scalar) for the k-th lane values `xs`.
  Lanes lanes(const vector<ValueId>& xs, int depth) {
    if (all_same(xs)) return Lanes{xs[0], true};
    for (ValueId x : xs)
      if (!scalar_f64(x)) return Lanes{};
    vector<uint32_t> key;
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

  Lanes compute(const vector<ValueId>& xs, int depth) {
    const size_t n = xs.size();
    if (const ValueId cv = try_const_vec(xs, 1); cv.valid())
      return Lanes{cv, false};
    Lanes out;
    if (extract_lanes(xs, &out)) return out;
    const std::optional<Op> first_opt = def(xs[0]);
    if (!first_opt) return leaf(xs);
    const Op first = *first_opt;
    if (depth >= kMaxDepth || def_pos_of(xs[0]) < 0 || first.n_out != 1 ||
        first.n_regions != 0 || !elementwise(first) ||
        !lanes_match_op(xs, first, false))
      return leaf(xs);
    for (int k = 0; k < first.n_in; ++k)
      if (m_.type(m_.in(first, k)).size() != 1) return leaf(xs);
    vector<Lanes> args;
    bool all_invariant = true;
    for (int k = 0; k < first.n_in; ++k) {
      const Lanes a = lanes(op_column(xs, k), depth + 1);
      if (!a.v.valid()) return leaf(xs);
      all_invariant &= a.invariant;
      args.push_back(a);
    }
    return emit_lane_op(first, args, n, all_invariant, xs[0]);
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
                             vector<vector<int32_t>>* out) {
    out->clear();
    const vector<int32_t>& d = s.idata;
    if (!has_op_trait(s.opcode, op_trait::kMergeableIdataDensity))
      return d.empty();
    if (d.empty()) return false;
    if (!is_grouped_int_density(s.opcode)) return out->push_back(d), true;
    const int32_t mask = d.back();
    const size_t end = d.size() - 1;
    size_t at = 0;
    for (int k = 0; k < 2; ++k) {
      if (at >= end) return false;
      const int64_t c = d[at++];
      if (c < 1 || (size_t)c > end - at || (((mask >> k) & 1) && c != 1))
        return false;
      out->emplace_back(d.begin() + (ptrdiff_t)at,
                        d.begin() + (ptrdiff_t)(at + (size_t)c));
      at += (size_t)c;
    }
    return at == end && (mask >> 2) == 0;
  }

  // A density call that a compound term may hold, and the w elements that
  // its lane adds.
  bool density_node(const Op& op, int64_t* width) const {
    const KernelSite* s = mergeable_density_site(op, true);
    if (!s || !scalar_f64(m_.out(op)) || outcome_idata_header(s->opcode) != 0)
      return false;
    int64_t w = 1;
    const auto widen = [&](int64_t n) {
      return n == 1 || (n >= 1 && (w == 1 || n == w) && (w = n, true));
    };
    for (int k = 0; k < op.n_in; ++k) {
      const Type& t = m_.type(m_.in(op, k));
      if (t.elem != Elem::F64 || !widen(t.size())) return false;
    }
    vector<vector<int32_t>> groups;
    if (!outcome_groups(*s, &groups)) return false;
    for (const auto& g : groups)
      if (!widen((int64_t)g.size())) return false;
    return *width = w, true;
  }

  bool is_node(ValueId x) const {
    if (!scalar_f64(x) || uses_of(x) != 1 || def_pos_of(x) < 0) return false;
    const std::optional<Op> op = def(x);
    int64_t w;
    return op && !op_tree_has_dyn(m_, *op, reg_dyn_) &&
           (elementwise_node(m_, *op) || density_node(*op, &w));
  }

  // Appends the shape of node `x` to `key`, and its body position and its
  // nodes' to `own`. Counts the density calls; `wide` when one adds more
  // than one element or reads integer groups.
  void shape(ValueId x, vector<int64_t>& key, vector<size_t>& own,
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
      vector<vector<int32_t>> groups;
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

  void shape_of(ValueId x, Shape& s) const {
    s.key.clear();
    s.own.clear();
    s.densities = 0;
    s.wide = false;
    shape(x, s.key, s.own, &s.densities, &s.wide);
  }

  vector<Compound> find_compounds() const {
    const vector<int64_t> depth = depths();
    vector<Compound> groups;
    std::map<vector<int64_t>, size_t> group_of;
    vector<bool> open;
    Shape sh;
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const Op op = m_.op(body_ops_[p]);
      if (op.kind == OpKind::TargetAdd && op.n_in == 1 &&
          !op_tree_has_dyn(m_, op, reg_dyn_) && is_node(m_.in(op, 0))) {
        const ValueId x = m_.in(op, 0);
        shape_of(x, sh);
        // A lone scalar density call is find_runs' term.
        if (sh.densities == 0 || (sh.own.size() == 1 && !sh.wide)) continue;
        const int32_t dp = def_pos_of(x);
        if (dp < 0) continue;
        sh.key.push_back(depth[(size_t)dp]);
        const auto it = group_of.emplace(sh.key, groups.size());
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
    vector<Compound> out;
    for (Compound& c : groups)
      if (valid_run_len(c.at.size())) out.push_back(std::move(c));
    return out;
  }

  // Appends to `key` what names the value of node `x`: its ops, the
  // outcomes and the numbers of its leaves. False when a leaf has no
  // number.
  bool lane_name(ValueId x, vector<int64_t>& key) {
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
    // Leave heavily repeated compound terms to pass_cse +
    // pass_split_target_sums so duplicate terms stay scalar (and avoid
    // emitting a vector kElementwiseBit + pairwise_sum call for a small
    // deduplicated set).
    {
      std::set<vector<int64_t>> seen;
      vector<int64_t> key;
      bool named = true;
      for (size_t k = 0; named && k < c.roots.size(); ++k) {
        key.clear();
        named = lane_name(c.roots[k], key);
        seen.insert(key);
      }
      if (named && seen.size() * 2 <= c.roots.size()) {
        if (trace_)
          ::stanli::emit_diagnosticf(
              "reroll: compound term x%zu (%zu distinct) left to CSE",
              c.roots.size(), seen.size());
        return 0;
      }
    }
    const Pending p = start();
    const Lanes l = node_lanes(c.roots);
    if (!l.v.valid() || l.invariant) {
      b_.rollback(p.mark);
      return 0;
    }
    // Small w==1 compound runs: skip when there are too few vector elementwise
    // ops to amortize gather/reduce overhead, or when an outcome-dependent
    // lgamma density repeats outcomes enough for scalar CSE to collapse them.
    if (c.roots.size() <= kRerollCost.small_compound_max_lanes) {
      Shape sh, rsh;
      shape_of(c.roots[0], sh);
      bool multi_elem = false, outcome_cse = false;
      int64_t lane_bytes = 0;
      for (size_t q : sh.own) {
        const Op op = m_.op(body_ops_[q]);
        lane_bytes += estimated_op_bytes(m_, op);
        int64_t w = 1;
        if (!density_node(op, &w)) continue;
        multi_elem |= w > 1;
        const uint16_t opc = m_.sites[op.aux].opcode;
        if (outcome_cse || !has_outcome_lgamma(opc)) continue;
        vector<int32_t> uniq_y;
        for (ValueId r : c.roots) {
          shape_of(r, rsh);
          for (size_t rq : rsh.own)
            if (const Op rop = m_.op(body_ops_[rq]);
                rop.kind == OpKind::CallKernel &&
                m_.sites[rop.aux].opcode == opc &&
                !m_.sites[rop.aux].idata.empty())
              uniq_y.push_back(m_.sites[rop.aux].idata[0]);
        }
        std::sort(uniq_y.begin(), uniq_y.end());
        uniq_y.erase(std::unique(uniq_y.begin(), uniq_y.end()), uniq_y.end());
        outcome_cse = uniq_y.size() * 2 <= c.roots.size();
      }
      const int64_t unrolled_bytes =
          static_cast<int64_t>(c.roots.size()) * lane_bytes;
      const bool over_budget =
          unrolled_bytes > kRerollCost.small_compound_unroll_bytes;
      if (!multi_elem && !over_budget &&
          (vector_ops_ < kRerollCost.small_compound_min_vec_ops ||
           outcome_cse)) {
        b_.rollback(p.mark);
        if (outcome_cse &&
            vector_ops_ >= kRerollCost.small_compound_min_vec_ops &&
            rewrite_heavy_additive_tail(c, splice))
          return 1;
        if (trace_)
          emit_diagnosticf(
              "reroll: compound term x%zu skipped (vector_ops=%d "
              "outcome_cse=%d est_bytes=%lld)",
              c.roots.size(), vector_ops_, (int)outcome_cse,
              (long long)unrolled_bytes);
        return 0;
      }
    }
    const ValueId lp =
        m_.type(l.v).size() == 1
            ? l.v
            : b_.reduce(ReduceOp::Sum, l.v, SumGrouping::Pairwise);
    rr_emit_target_add(lp, m_.op(body_ops_[c.at.back()]).flags);
    finish(p, c.at.back(), splice);
    Shape sh;
    for (size_t k = 0; k < c.at.size(); ++k) {
      splice.mark_gone(c.at[k]);
      mark_shape_gone(c.roots[k], sh, splice);
    }
    trace_counts("compound term", c.at.size());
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
    const auto is_root_bin = [](const Op& op, uint16_t sub) {
      return op.kind == OpKind::Binary && op.sub == sub && op.law == 0 &&
             op.flags == 0 && op.n_in == 2;
    };
    const Op r0 = *def(c.roots[0]);
    const BinaryOp rop = static_cast<BinaryOp>(r0.sub);
    if (!is_root_bin(r0, r0.sub) ||
        (rop != BinaryOp::Add && rop != BinaryOp::Sub))
      return false;
    // Try each side as the density-free tail (Sub only supports rhs tail).
    const auto has_heavy_op = [&](const vector<size_t>& own) {
      for (size_t q : own) {
        const Op op = m_.op(body_ops_[q]);
        if ((op.kind == OpKind::Unary &&
             (unary_block_flags((UnaryOp)op.sub) & kBlockHeavy)) ||
            (op.kind == OpKind::Binary &&
             (binary_block_flags((BinaryOp)op.sub) & kBlockHeavy)))
          return true;
      }
      return false;
    };
    int tail_side = -1;
    Shape tsh;
    for (int side = 1; side >= 0; --side) {
      if (rop == BinaryOp::Sub && side == 0) continue;
      const ValueId cand = m_.in(r0, side);
      if (!is_node(cand)) continue;
      shape_of(cand, tsh);
      if (tsh.densities == 0 && !tsh.wide && has_heavy_op(tsh.own) &&
          scalar_f64(m_.in(r0, 1 - side))) {
        tail_side = side;
        break;
      }
    }
    if (tail_side < 0) return false;
    const int kept_side = 1 - tail_side;
    vector<ValueId> tails;
    tails.reserve(c.roots.size());
    for (size_t i = 0; i < c.roots.size(); ++i) {
      const Op ri = *def(c.roots[i]);
      if (uses_of(c.roots[i]) != 1 || !is_root_bin(ri, r0.sub) ||
          !is_node(m_.in(ri, tail_side)) || !scalar_f64(m_.in(ri, kept_side)))
        return false;
      tails.push_back(m_.in(ri, tail_side));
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
    vector<ValueId> ins2(2);
    for (size_t i = 0; i < c.roots.size(); ++i) {
      const ValueId kv = m_.in(*def(c.roots[i]), kept_side);
      ins2[0] = l.v;
      ins2[1] = b_.constant_i32(static_cast<int32_t>(i));
      const ValueId tv = b_.emit1(OpKind::Extract, 0, ins2,
                                  scalar_type(m_.type(l.v).flags), 0, 0, 0);
      ins2[tail_side] = tv;
      ins2[kept_side] = kv;
      const ValueId combined =
          b_.emit1(OpKind::Binary, r0.sub, ins2,
                   scalar_type(m_.type(kv).flags | m_.type(tv).flags), 0, 0, 0);
      rr_emit_target_add(combined, m_.op(body_ops_[c.at[i]]).flags);
    }
    finish(p, c.at.back(), splice);
    for (size_t i = 0; i < c.roots.size(); ++i) {
      splice.mark_gone(c.at[i]);
      if (const int32_t dp = def_pos_of(c.roots[i]); dp >= 0)
        splice.mark_gone(static_cast<size_t>(dp));
      mark_shape_gone(tails[i], tsh, splice);
    }
    if (trace_)
      ::stanli::emit_diagnosticf(
          "reroll: heavy additive tail x%zu leaves=%d gathers=%d vector_ops=%d "
          "side=%d",
          c.at.size(), leaves_, gathers_, vector_ops_, tail_side);
    return true;
  }

  // One vector (or one shared scalar) for the node column `xs`.
  Lanes node_lanes(const vector<ValueId>& xs) {
    const size_t n = xs.size();
    const Op first = *def(xs[0]);  // a copy: emitting may move m_.ops
    int64_t w = 1;
    if (density_node(first, &w)) return density_lanes(xs, w);
    vector<Lanes> args;
    bool all_invariant = true;
    for (int k = 0; k < first.n_in; ++k) {
      const vector<ValueId> col = op_column(xs, k);
      const Lanes a = is_node(col[0]) ? node_lanes(col) : lanes(col, 0);
      if (!a.v.valid()) return Lanes{};
      all_invariant &= a.invariant;
      args.push_back(a);
    }
    return emit_lane_op(first, args, n, all_invariant, ValueId{});
  }

  // The w-element arguments `xs` of the lanes, concatenated.
  ValueId wide_lanes(const vector<ValueId>& xs, int64_t w, int depth = 0) {
    uint8_t sv = 0;
    for (ValueId x : xs) {
      const Type& t = m_.type(x);
      if (t.elem != Elem::F64 || t.size() != w) return ValueId{};
      sv |= (uint8_t)(t.flags & kStaticVar);
    }
    const ValueId v = wide_values(xs, w, depth);
    if (v.valid()) m_.types[v.v].flags |= sv;
    return v;
  }

  // Each lane's scalar of `a`, once for each of its w elements.
  ValueId repeat(const Lanes& a, size_t n, int64_t w) {
    if (a.invariant || w == 1) return a.v;
    return rows_of(n).spread(a.v, w, true);
  }

  ValueId wide_values(const vector<ValueId>& xs, int64_t w, int depth = 0) {
    const size_t n = xs.size();
    if (all_same(xs)) return rows_of(n).spread(flat_vec(xs[0]), w, false);
    if (const ValueId cv = try_const_vec(xs, w); cv.valid()) return cv;
    if (const ValueId v = wide_op(xs, w, depth); v.valid()) return v;
    const std::optional<Op> g0 = def(xs[0]);
    if (g0 && is_const_gather_op(*g0)) {
      const ValueId base = m_.in(*g0, 0);
      const Type bt = m_.type(base);
      bool ok = bt.elem == Elem::F64 && bt.rank == 1;
      vector<int32_t> idx;
      for (size_t l = 0; ok && l < n; ++l)
        ok = gather_const_indices(xs[l], base, w, &idx);
      if (ok) {
        ++gathers_;
        return b_.gather(base, b_.constant_ivec(idx));
      }
    }
    ++leaves_;
    vector<ValueId> parts;
    for (ValueId x : xs) parts.push_back(flat_vec(x));
    return b_.concat(parts);
  }

  // The lanes' vectors of w elements when every lane computes its own with
  // the same op, read only there: an elementwise op of scalars (each lane's
  // repeated w times) and vectors of w elements, a Concat of such pieces
  // (one Gather of their concatenation), or a call that has a grouped form
  // (rows_site).
  ValueId wide_op(const vector<ValueId>& xs, int64_t w, int depth) {
    const size_t n = xs.size();
    const std::optional<Op> f = def(xs[0]);
    if (!f || depth >= kMaxDepth || f->n_out != 1 || f->n_regions != 0)
      return ValueId{};
    const Op first = *f;
    if (!lanes_match_op(xs, first, true)) return ValueId{};
    const auto width = [&](int k) { return m_.type(m_.in(first, k)).size(); };
    if (first.kind == OpKind::CallKernel) {
      KernelSite rows;
      if ((KernelCall)first.sub != KernelCall::Forward || first.n_in != 1 ||
          !rows_site(m_.sites[first.aux], (int64_t)n, &rows) ||
          rows.out_len != (int64_t)n * w)
        return ValueId{};
      const ValueId in = wide_lanes(op_column(xs, 0), w, depth + 1);
      if (!in.valid()) return ValueId{};
      // The lanes' calls cannot throw either: dead code removal drops them.
      for (ValueId x : xs) m_.clear_op_flags(def_op_[x.v], kMayThrow);
      return rows_of(n).call(first, std::move(rows), {in},
                             vec_type((int64_t)n * w, static_var({in})));
    }
    if (first.kind == OpKind::Concat) {
      vector<ValueId> pieces;
      vector<int64_t> widths;
      int64_t total = 0;
      for (int k = 0; k < first.n_in; ++k) {
        pieces.push_back(wide_lanes(op_column(xs, k), width(k), depth + 1));
        widths.push_back(width(k));
        total += (int64_t)n * width(k);
        if (!pieces.back().valid()) return ValueId{};
      }
      return rows_of(n).concat(pieces, widths,
                               vec_type(total, static_var(pieces)));
    }
    if (!elementwise(first)) return ValueId{};
    vector<ValueId> ins;
    for (int k = 0; k < first.n_in; ++k) {
      ValueId v;
      if (width(k) == 1) {
        const Lanes a = lanes(op_column(xs, k), depth + 1);
        if (!a.v.valid()) return ValueId{};
        v = repeat(a, n, w);
        // Unary and Ternary take operands of one shape.
        if (a.invariant && first.kind != OpKind::Binary)
          v = bcast_vec(v, (int64_t)n * w);
      } else if (width(k) == w) {
        v = wide_lanes(op_column(xs, k), w, depth + 1);
      }
      if (!v.valid()) return ValueId{};
      ins.push_back(v);
    }
    return rows_of(n).elementwise(first, ins,
                                  vec_type((int64_t)n * w, static_var(ins)));
  }

  // A rows run as one call of the rows form: the lanes' outcomes, and their
  // vectors laid end to end.
  bool emit_rows(const Run& run) {
    const size_t n = run.at.size();
    vector<ValueId> ys, zs;
    for (size_t p : run.at) {
      const Op call = call_at(p);
      ys.push_back(m_.in(call, 0));
      zs.push_back(m_.in(call, 1));
    }
    KernelSite rows;
    if (!rows_site(m_.sites[run.site], (int64_t)n, &rows)) return false;
    const Lanes y = lanes(ys, 0);
    const ValueId z = wide_lanes(zs, rows.in_len[1] / (int64_t)n);
    if (!y.v.valid() || !z.valid()) return false;
    const ValueId yv = y.invariant ? bcast_vec(y.v, (int64_t)n) : y.v;
    const ValueId lp =
        rows_of(n).call(call_at(run.at[0]), std::move(rows), {yv, z},
                        scalar_type(static_var({yv, z})));
    rr_emit_target_add(lp, m_.op(body_ops_[run.at.back()]).flags);
    return true;
  }

  [[gnu::noinline]] ValueId rr_call_kernel1_vec(uint32_t site,
                                                const vector<ValueId>& ins,
                                                Type out) {
    out.flags = static_var(ins);
    return b_.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins, out,
                    site, 0, m_.sites[site].may_throw ? kMayThrow : 0);
  }
  [[gnu::noinline]] void rr_emit_target_add(ValueId lp, uint8_t flags) {
    b_.emit(OpKind::TargetAdd, 0, {lp}, {}, 0, 0, flags);
  }

  // One vector of the lanes' terms (or one shared scalar term) for the
  // density column `xs`, each lane adding w elements.
  Lanes density_lanes(const vector<ValueId>& xs, int64_t w) {
    const size_t n = xs.size();
    vector<Op> calls;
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
      vector<ValueId> ins;
      for (int k = 0; k < calls[0].n_in; ++k) ins.push_back(m_.in(calls[0], k));
      const ValueId v =
          rr_call_kernel1_vec(b_.add_site(site0), ins, Type::scalar());
      return Lanes{v, true};
    }
    const int64_t total = (int64_t)n * w;
    if (total > INT32_MAX) return Lanes{};
    vector<ValueId> ins;
    vector<int64_t> lens;
    for (int k = 0; k < calls[0].n_in; ++k) {
      const vector<ValueId> col = col_of(calls, k);
      ValueId v = m_.type(col[0]).size() == 1 ? [&] {
        const Lanes a = lanes(col, 0);
        return a.v.valid() ? repeat(a, n, w) : ValueId{};
      }()
                                              : wide_lanes(col, w);
      if (!v.valid()) return Lanes{};
      ins.push_back(v);
      lens.push_back(m_.type(v).size());
    }
    vector<int32_t> idata;
    vector<vector<vector<int32_t>>> outcomes(n);
    for (size_t l = 0; l < n; ++l)
      if (!outcome_groups(m_.sites[calls[l].aux], &outcomes[l])) return Lanes{};
    const size_t n_groups = outcomes[0].size();
    const bool grouped = is_grouped_int_density(site0.opcode);
    for (size_t g = 0; g < n_groups; ++g) {
      if (grouped) idata.push_back((int32_t)total);
      for (size_t l = 0; l < n; ++l) {
        const vector<int32_t>& o = outcomes[l][g];
        for (int64_t j = 0; j < w; ++j)
          idata.push_back(o[o.size() == 1 ? 0 : (size_t)j]);
      }
    }
    if (grouped) idata.push_back(0);  // no group broadcasts
    ValueId e = emit_bound_call(
        site0.opcode, (uint8_t)(site0.variant | DensityMode::kElementwiseBit),
        lens, total, std::move(idata), site0.adjoint_mask, ins,
        Type::vec((int32_t)total));
    if (!e.valid()) return Lanes{};
    ++vector_ops_;
    if (w > 1) {
      // Activity analysis prunes the pullback where nothing needs it;
      // kStaticVar, the MIR's type, is not set on every active value.
      e = emit_bound_call(
          OP_REDUCE_ROWS, (uint8_t)ReduceOp::Sum, {total}, (int64_t)n,
          {(int32_t)w, (int32_t)SumGrouping::InOrder, 0, (int32_t)w, 1}, 1, {e},
          Type::vec((int32_t)n));
      if (!e.valid()) return Lanes{};
    }
    return Lanes{e, false};
  }

  bool emit(const Run& run) {
    const size_t n = run.at.size();
    vector<Op> calls;
    calls.reserve(n);
    for (size_t p : run.at) calls.push_back(call_at(p));
    const KernelSite& first_site = m_.sites[run.site];
    const uint16_t opcode = first_site.opcode;
    const uint8_t variant = first_site.variant;
    const uint8_t adjoint_mask = first_site.adjoint_mask;
    vector<int32_t> idata;
    if (has_op_trait(opcode, op_trait::kMergeableIdataDensity)) {
      for (const Op& c : calls) idata.push_back(m_.sites[c.aux].idata[0]);
      if (!first_site.idata.empty())
        idata.insert(idata.end(), first_site.idata.begin() + 1,
                     first_site.idata.end());
    }
    vector<ValueId> ins;
    vector<int64_t> lens;
    for (int k = 0; k < calls[0].n_in; ++k) {
      const vector<ValueId> col = col_of(calls, k);
      const Lanes a = lanes(col, 0);
      // A container argument (the cutpoints) must be one value for every
      // lane, not a vector built from the lanes' values.
      if (!a.v.valid() ||
          (m_.type(col[0]).size() != 1 && !(a.invariant && a.v == col[0])))
        return false;
      ins.push_back(a.v);
      lens.push_back(m_.type(a.v).size());
    }
    const ValueId lp =
        emit_bound_call(opcode, variant, lens, 1, std::move(idata),
                        adjoint_mask, ins, Type::scalar());
    if (!lp.valid()) return false;
    rr_emit_target_add(lp, m_.op(body_ops_[run.at.back()]).flags);
    return true;
  }

  Module& m_;
  uint32_t fn_;
  RegionId body_;
  Builder b_;
  bool trace_ = false;
  vector<OpId> body_ops_;
  vector<uint8_t> reg_dyn_;
  vector<OpId> def_op_;
  vector<int32_t> def_pos_;
  vector<uint32_t> uses_;
  // The body position of the Insert that stores into each value.
  vector<int32_t> consumer_;
  static constexpr uint32_t kUnset = kNone - 1;
  vector<uint32_t> numbers_;
  std::map<vector<int64_t>, uint32_t> names_;
  std::map<std::pair<uint32_t, vector<int32_t>>, ValueId> gather_memo_;
  std::map<vector<uint32_t>, Lanes> memo_;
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
