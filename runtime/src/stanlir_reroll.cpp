// pass_reroll_densities (stanli/stanlir_passes.hpp): a run of scalar density
// calls that an unrolled loop added to the target becomes one vector call.
//
// Lowering unrolls a loop whose rolled body needs the loop variable as a
// compile-time integer, such as an integer outcome y[i] or a data index
// x[g[i]]. Each trip then leaves a copy of the body in the function's
// top-level region: a scalar density call whose result only its TargetAdd
// reads, and the scalar ops that compute the call's arguments. The trips of
// one loop are lanes of the same computation, so the k-th argument of every
// lane can be computed as one vector:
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
// Outside FpMode::Strict, lanes that compute equal values (the same pure op
// of equal operands, by value numbering) share one copy: a value equal in
// every lane is one scalar, and lanes with few distinct values gather them
// from one concatenation. A gather of a gather by constant indices reads the
// first gather's source.
//
// Outside FpMode::Strict, a run whose lanes compute few distinct terms (the
// same outcome and equal arguments, ch12_m12_4's 9,930 lanes of 7 terms)
// stays scalar: pass_cse merges the equal calls and pass_split_target_sums
// adds each distinct term once, times its count.
//
// Outside FpMode::Strict, the lanes of a partial credit model
// (gpcm_latent_reg_irt), categorical(y | softmax(cumsum(append_row(0,
// a * b - seg)))) with one item's thresholds seg and slope a, become one
// categorical_logit_glm per item (Reroller::CatLane), as lane partitioning
// rewrote them before StanLIR. The GLM normalizes each row's logits in its
// own order, so the result moves by rounding.
//
// FpMode::Strict keeps the adjoint of every parameter-dependent value
// accumulating as the scalar program does: lanes never share a value that
// each computed, a lane that reads one element of a container reads it
// through a gather (whose pullback adds the lanes' adjoints in turn), and an
// op whose operand is one parameter-dependent value for every lane stays
// scalar, its lanes concatenated. The vector density kernel may still round
// an element's derivative differently from the scalar kernel, within the
// strict tier's 10 ULP.
#include <stanli/debug_switch.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_passes.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stanli {
namespace ir {
namespace {

// A Concat holds at most this many operands (Op::n_in).
constexpr size_t kMaxLanes = 0xFFFF;
// Lane expressions deeper than this are concatenated from their lanes.
constexpr int kMaxDepth = 48;
// Outside strict mode, a run stays scalar for pass_cse when its lanes
// compute at most this many distinct terms, each at least kRepeatsMin
// times on average (Reroller::repeats).
constexpr size_t kRepeatedLanesMax = 64;
constexpr size_t kRepeatsMin = 8;

bool has_int_groups(uint16_t opcode) {
  return opcode == OP_BINOMIAL_LPMF || opcode == OP_BINOMIAL_LOGIT_LPMF ||
         opcode == OP_BETA_BINOMIAL_LPMF;
}

void walk(const Module& m, uint32_t r, const std::function<void(uint32_t)>& f) {
  for (uint32_t oi : m.regions[r].ops) {
    f(oi);
    const Op& op = m.ops[oi];
    for (uint16_t k = 0; k < op.n_regions; ++k) walk(m, op.first_region + k, f);
  }
}

class Reroller {
 public:
  Reroller(Module& m, uint32_t fn, FpMode mode)
      : m_(m),
        fn_(fn),
        body_(m.functions[fn].body),
        strict_(mode == FpMode::Strict),
        b_(m) {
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
      if (!splice.gone.empty()) {
        apply(splice);
        index();
      }
    }
    {
      Splice splice;
      for (const Run& run : find_runs()) done += rewrite(run, splice);
      if (!splice.gone.empty()) {
        apply(splice);
        index();
      }
    }
    if (!strict_) {
      Splice splice;
      for (const Item& item : find_items()) done += rewrite(item, splice);
      if (!splice.gone.empty()) apply(splice);
    }
    return done;
  }

 private:
  struct Run {
    std::vector<size_t> at;  // body positions of the TargetAdds
    uint32_t site = 0;       // the first lane's site
  };
  struct Lanes {
    ValueId v;
    bool invariant = false;  // v is one scalar that every lane reads
  };
  // A chain of Inserts that stores one scalar into every element of a
  // container once, each Insert the only reader of the one before.
  struct Chain {
    std::vector<size_t> at;     // body positions of the Inserts
    std::vector<ValueId> vals;  // the stored values, in element order
  };
  // One lane of a partial credit model (gpcm_latent_reg_irt's pcm):
  //
  //   p = a * b                    (two scalars)
  //   d = p - seg                  (seg: a vector of m thresholds)
  //   z = cumsum(concat(0, d))     (length m + 1)
  //   lp = categorical(y | softmax(z))  or  categorical_logit(y | z)
  //   target += lp
  //
  // Since cumsum is linear, z[j] = j * p - sum_{i <= j} seg[i]: the lanes
  // of one item, which share seg and one of the two factors (the slope s),
  // are the rows of categorical_logit_glm(y | x, -cumsum(concat(0, seg)),
  // s * [0, 1, ..., m]) with x the other factor of each lane.
  struct CatLane {
    size_t at = 0;        // body position of the TargetAdd
    ValueId mul;          // p
    ValueId seg;          // the thresholds
    int32_t outcome = 0;  // 1-based
    uint8_t propto = 0;
    std::vector<size_t> own;  // body positions of the lane's own ops
  };
  struct Item {
    std::vector<CatLane> lanes;
    int slope = 0;  // the operand of p that every lane shares
  };
  // New ops by the body position that they go before, and the body
  // positions that go.
  struct Splice {
    std::unordered_map<size_t, std::vector<uint32_t>> before;
    std::unordered_set<size_t> gone;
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
    return Pending{m_.regions[body_].ops.size(), b_.mark()};
  }
  void finish(const Pending& p, size_t at, Splice& splice) {
    std::vector<uint32_t>& ops = m_.regions[body_].ops;
    std::vector<uint32_t>& slot = splice.before[at];
    slot.insert(slot.end(), ops.begin() + (ptrdiff_t)p.region_ops, ops.end());
    ops.resize(p.region_ops);
  }

  void apply(const Splice& splice) {
    std::vector<uint32_t> out;
    out.reserve(body_ops_.size());
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const auto it = splice.before.find(p);
      if (it != splice.before.end())
        out.insert(out.end(), it->second.begin(), it->second.end());
      if (!splice.gone.count(p)) out.push_back(body_ops_[p]);
    }
    m_.regions[body_].ops = std::move(out);
  }

  int rewrite(const Run& run, Splice& splice) {
    if (repeats(run)) {
      if (trace_)
        std::fprintf(stderr,
                     "reroll: %s x%zu left to CSE: few distinct lanes\n",
                     opcode_name(m_.sites[run.site].opcode), run.at.size());
      return 0;
    }
    const Pending p = start();
    if (!emit(run)) {
      b_.rollback(p.mark);
      return 0;
    }
    finish(p, run.at.back(), splice);
    for (size_t q : run.at) {
      splice.gone.insert(q);
      splice.gone.insert((size_t)def_pos_[m_.in(m_.ops[body_ops_[q]], 0).v]);
    }
    if (trace_)
      std::fprintf(stderr,
                   "reroll: %s x%zu leaves=%d gathers=%d vector_ops=%d\n",
                   opcode_name(m_.sites[run.site].opcode), run.at.size(),
                   leaves_, gathers_, vector_ops_);
    return 1;
  }

  int rewrite(const Chain& chain, Splice& splice) {
    const Pending p = start();
    const Lanes l = lanes(chain.vals, 0);
    if (!l.v.valid()) {
      b_.rollback(p.mark);
      return 0;
    }
    const ValueId last = m_.out(m_.ops[body_ops_[chain.at.back()]]);
    Type t = m_.type(last);
    ValueId v = l.v;
    if (l.invariant)
      v = b_.broadcast(v,
                       vec_type((int64_t)chain.vals.size(), m_.type(v).flags));
    if (t.rank != 1) {
      t.flags = (uint8_t)(m_.type(v).flags & kStaticVar);
      v = b_.reshape(v, t);
    }
    finish(p, chain.at.back(), splice);
    replace_uses(last, v);
    for (size_t q : chain.at) {
      splice.gone.insert(q);
      // layout_values gives every value of the module storage, read or
      // not: a removed version keeps one element, not the container.
      Type& t = m_.types[m_.out(m_.ops[body_ops_[q]]).v];
      t = Type::scalar(t.elem);
    }
    if (trace_)
      std::fprintf(stderr,
                   "reroll: insert chain x%zu leaves=%d gathers=%d "
                   "vector_ops=%d\n",
                   chain.at.size(), leaves_, gathers_, vector_ops_);
    return 1;
  }

  // Outside FpMode::Strict, whether a run's lanes compute few distinct
  // terms: the same outcome and equal arguments (by value numbering) in
  // most lanes. pass_cse then merges the equal calls, and
  // pass_split_target_sums adds each distinct term once, times its count,
  // which costs far less than a vector call that evaluates every lane
  // (ch12_m12_4: 9,930 lanes of 7 terms).
  bool repeats(const Run& run) {
    if (strict_) return false;
    std::set<std::vector<int64_t>> distinct;
    std::vector<int64_t> key;
    for (size_t q : run.at) {
      const Op& call = *def(m_.in(m_.ops[body_ops_[q]], 0));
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

  // The single-output kernel call that defines v, read only `readers`
  // times.
  const Op* kernel_def(ValueId v, uint16_t opcode, uint32_t readers) const {
    const Op* op = def(v);
    if (!op || def_pos_[v.v] < 0 || op->kind != OpKind::CallKernel ||
        op->sub != (uint16_t)KernelCall::Forward || op->n_out != 1 ||
        uses_[v.v] != readers)
      return nullptr;
    const KernelSite& site = m_.sites[op->aux];
    if (site.opcode != opcode || site.udata || site.stateful) return nullptr;
    return op;
  }

  bool cat_lane(size_t at, CatLane* out) const {
    const Op& ta = m_.ops[body_ops_[at]];
    if (ta.kind != OpKind::TargetAdd || ta.n_in != 1) return false;
    CatLane c;
    c.at = at;
    c.own.push_back(at);
    const Op* cat = kernel_def(m_.in(ta, 0), OP_CATEGORICAL, 1);
    if (!cat || cat->n_in != 2) return false;
    c.own.push_back((size_t)def_pos_[m_.in(ta, 0).v]);
    const uint8_t variant = m_.sites[cat->aux].variant;
    if (!(variant & kCategoricalScalarOutcome) ||
        (variant & kCategoricalRows) || !(variant & kCategoricalArgAutodiff))
      return false;
    c.propto = (variant & kCategoricalPropto) ? 1 : 0;
    double y;
    if (!const_scalar(m_.in(*cat, 0), &y)) return false;
    ValueId z = m_.in(*cat, 1);
    if (!(variant & kCategoricalLogit)) {
      const Op* sm = kernel_def(z, OP_SOFTMAX, 1);
      if (!sm || sm->n_in != 1) return false;
      c.own.push_back((size_t)def_pos_[z.v]);
      z = m_.in(*sm, 0);
    }
    const Op* cs = kernel_def(z, OP_CUMSUM, 1);
    if (!cs || cs->n_in != 1 || m_.sites[cs->aux].variant != 0) return false;
    c.own.push_back((size_t)def_pos_[z.v]);
    // The concatenation: lowering may compute its cumsum more than once,
    // the copies unread.
    const ValueId cc = m_.in(*cs, 0);
    const Op* concat = def(cc);
    if (!concat || def_pos_[cc.v] < 0 || concat->kind != OpKind::Concat ||
        concat->n_in != 2)
      return false;
    uint32_t readers = 0;
    for (size_t q = (size_t)def_pos_[cc.v] + 1; q <= at; ++q) {
      const Op& op = m_.ops[body_ops_[q]];
      bool reads = false;
      for (int k = 0; k < op.n_in; ++k) reads |= m_.in(op, k) == cc;
      if (!reads) continue;
      ++readers;
      if (q == (size_t)def_pos_[z.v]) continue;
      if (op.kind != OpKind::CallKernel || op.n_out != 1 ||
          uses_[m_.out(op).v] != 0 || m_.sites[op.aux].opcode != OP_CUMSUM)
        return false;
      c.own.push_back(q);
    }
    if (readers != uses_[cc.v]) return false;
    c.own.push_back((size_t)def_pos_[cc.v]);
    double zero;
    if (!const_scalar(m_.in(*concat, 0), &zero) || zero != 0.0) return false;
    const ValueId d = m_.in(*concat, 1);
    const Op* sub = def(d);
    if (!sub || def_pos_[d.v] < 0 || uses_[d.v] != 1 ||
        sub->kind != OpKind::Binary || sub->sub != (uint16_t)BinaryOp::Sub ||
        sub->n_in != 2)
      return false;
    c.own.push_back((size_t)def_pos_[d.v]);
    c.mul = m_.in(*sub, 0);
    c.seg = m_.in(*sub, 1);
    const Type st = m_.type(c.seg);
    if (st.size_class != SizeClass::Static || st.elem != Elem::F64 ||
        st.rank != 1 || m_.type(d).size() != st.size())
      return false;
    const Op* mul = def(c.mul);
    if (!mul || def_pos_[c.mul.v] < 0 || uses_[c.mul.v] != 1 ||
        mul->kind != OpKind::Binary || mul->sub != (uint16_t)BinaryOp::Mul ||
        mul->n_in != 2 || !scalar_f64(c.mul) || !scalar_f64(m_.in(*mul, 0)) ||
        !scalar_f64(m_.in(*mul, 1)))
      return false;
    c.own.push_back((size_t)def_pos_[c.mul.v]);
    if (!(y >= 1 && y <= (double)st.size() + 1) || y != (double)(int32_t)y)
      return false;
    c.outcome = (int32_t)y;
    *out = std::move(c);
    return true;
  }

  // The lanes of each item, in body order, between which no op prints,
  // stops the program or adds to the target in a region.
  std::vector<Item> find_items() {
    std::vector<Item> items;
    std::map<std::pair<uint32_t, uint8_t>, size_t> item_of;
    std::vector<bool> open;
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      CatLane c;
      if (cat_lane(p, &c)) {
        const uint32_t k = number(c.seg);
        if (k == kNone) continue;
        const auto it =
            item_of.emplace(std::make_pair(k, c.propto), items.size());
        if (it.second || !open[it.first->second]) {
          it.first->second = items.size();
          items.emplace_back();
          open.push_back(true);
        }
        items[it.first->second].lanes.push_back(std::move(c));
      } else if (barrier(body_ops_[p])) {
        std::fill(open.begin(), open.end(), false);
      }
    }
    std::vector<Item> out;
    for (Item& item : items) {
      if ((int64_t)item.lanes.size() <= kPlainSumMax ||
          item.lanes.size() > kMaxLanes)
        continue;
      // The slope is the factor that every lane of the item shares.
      bool held[2];
      for (int k = 0; k < 2; ++k) {
        const uint32_t first = number(m_.in(*def(item.lanes[0].mul), k));
        held[k] = first != kNone;
        for (const CatLane& c : item.lanes)
          held[k] = held[k] && number(m_.in(*def(c.mul), k)) == first;
      }
      if (held[0] == held[1]) continue;
      item.slope = held[0] ? 0 : 1;
      out.push_back(std::move(item));
    }
    return out;
  }

  int rewrite(const Item& item, Splice& splice) {
    const Pending p = start();
    const size_t n = item.lanes.size();
    const CatLane& first = item.lanes[0];
    const int64_t m = m_.type(first.seg).size();
    std::vector<ValueId> xs(n);
    for (size_t l = 0; l < n; ++l)
      xs[l] = m_.in(*def(item.lanes[l].mul), 1 - item.slope);
    const Lanes x = lanes(xs, 0);
    if (!x.v.valid() || x.invariant) {
      b_.rollback(p.mark);
      return 0;
    }
    const ValueId slope = m_.in(*def(first.mul), item.slope);
    // alpha = -cumsum(concat(0, seg)), beta = slope * [0, 1, ..., m].
    KernelSite cs;
    if (!bind_kernel_site(OP_CUMSUM, 0, {m + 1}, m + 1, {}, nullptr, &cs)) {
      b_.rollback(p.mark);
      return 0;
    }
    cs.adjoint_mask = m_.type(first.seg).has(kStaticVar) ? 1 : 0;
    const ValueId padded = b_.concat({b_.constant_vec({0.0}), first.seg});
    const ValueId sums = b_.call_kernel(b_.add_site(std::move(cs)), {padded},
                                        {Type::vec((int32_t)(m + 1))})[0];
    const ValueId alpha = b_.unary(UnaryOp::Neg, sums);
    std::vector<double> steps((size_t)(m + 1));
    for (int64_t j = 0; j <= m; ++j) steps[(size_t)j] = (double)j;
    const ValueId beta =
        b_.binary(BinaryOp::Mul, slope, b_.constant_vec(steps));
    std::vector<int32_t> idata;
    for (const CatLane& c : item.lanes) idata.push_back(c.outcome);
    idata.insert(idata.end(), {(int32_t)n, 1, 0});
    const ValueId ins[3] = {x.v, alpha, beta};
    uint8_t mask = 0;
    for (int k = 0; k < 3; ++k)
      if (m_.type(ins[k]).has(kStaticVar)) mask |= (uint8_t)(1u << k);
    KernelSite site;
    if (!bind_kernel_site(
            OP_CATEGORICAL_LOGIT_GLM_LPMF,
            DensityMode{(uint8_t)(mask ? 0x7u : 0u), false, first.propto != 0}
                .byte(),
            {(int64_t)n, m + 1, m + 1}, 1, std::move(idata), nullptr, &site)) {
      b_.rollback(p.mark);
      return 0;
    }
    site.adjoint_mask = mask;
    const ValueId lp = b_.call_kernel(b_.add_site(std::move(site)),
                                      {x.v, alpha, beta}, {Type::scalar()})[0];
    const CatLane& last = item.lanes.back();
    b_.emit(OpKind::TargetAdd, 0, {lp}, {}, 0, 0,
            m_.ops[body_ops_[last.at]].flags);
    finish(p, last.at, splice);
    for (const CatLane& c : item.lanes)
      for (size_t q : c.own) splice.gone.insert(q);
    if (trace_)
      std::fprintf(stderr,
                   "reroll: categorical item x%zu width %lld leaves=%d "
                   "gathers=%d vector_ops=%d\n",
                   n, (long long)(m + 1), leaves_, gathers_, vector_ops_);
    return 1;
  }

  // Every reader of `from` reads `to` instead.
  void replace_uses(ValueId from, ValueId to) {
    walk(m_, body_, [&](uint32_t oi) {
      const Op& op = m_.ops[oi];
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
    return t.size_class == SizeClass::Static && t.elem == Elem::F64 &&
           (t.rank == 1 || (t.rank == 2 && t.layout == 0));
  }

  std::vector<Chain> find_chains() const {
    std::vector<Chain> chains;
    const auto insert_at = [&](size_t p) {
      const Op& op = m_.ops[body_ops_[p]];
      return op.kind == OpKind::Insert && op.n_out == 1 &&
             indexable(m_.type(m_.in(op, 0))) &&
             op.n_in == 2 + m_.type(m_.in(op, 0)).rank;
    };
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      if (!insert_at(p)) continue;
      // A chain starts at an Insert whose container no chain Insert made.
      {
        const ValueId x = m_.in(m_.ops[body_ops_[p]], 0);
        const int32_t q = def_pos_[x.v];
        if (q >= 0 && insert_at((size_t)q) && uses_[x.v] == 1) continue;
      }
      Chain c;
      const Type bt = m_.type(m_.in(m_.ops[body_ops_[p]], 0));
      const int64_t n = bt.size();
      std::vector<ValueId> by_index((size_t)n);
      size_t q = p;
      bool ok = true;
      while (true) {
        const Op& op = m_.ops[body_ops_[q]];
        int32_t i;
        const ValueId v = m_.in(op, op.n_in - 1);
        if (!linear_index(op, 1, bt, &i) || by_index[(size_t)i].valid() ||
            !scalar_f64(v)) {
          ok = false;
          break;
        }
        by_index[(size_t)i] = v;
        c.at.push_back(q);
        const ValueId y = m_.out(op);
        const int32_t next = consumer_[y.v];
        if (uses_[y.v] != 1 || next < 0 || !insert_at((size_t)next)) break;
        q = (size_t)next;
      }
      if (!ok || (int64_t)c.at.size() != n || n <= kPlainSumMax ||
          (size_t)n > kMaxLanes)
        continue;
      c.vals = std::move(by_index);
      chains.push_back(std::move(c));
    }
    return chains;
  }

  void index() {
    body_ops_ = m_.regions[body_].ops;
    const size_t n = m_.types.size();
    def_op_.assign(n, kNone);
    def_pos_.assign(n, -1);
    uses_.assign(n, 0);
    walk(m_, body_, [&](uint32_t oi) {
      const Op& op = m_.ops[oi];
      for (int k = 0; k < op.n_in; ++k) ++uses_[m_.in(op, k).v];
      for (int k = 0; k < op.n_out; ++k) def_op_[m_.out(op, k).v] = oi;
    });
    for (ValueId v : m_.functions[fn_].results) ++uses_[v.v];
    consumer_.assign(n, -1);
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const Op& op = m_.ops[body_ops_[p]];
      for (int k = 0; k < op.n_out; ++k) def_pos_[m_.out(op, k).v] = (int32_t)p;
      if (op.kind == OpKind::Insert) consumer_[m_.in(op, 0).v] = (int32_t)p;
    }
  }

  bool scalar_f64(ValueId v) const {
    const Type& t = m_.type(v);
    return t.size() == 1 && t.elem == Elem::F64 &&
           t.size_class == SizeClass::Static;
  }

  // The site of the density call that is a TargetAdd's whole term.
  bool density_term(const Op& ta, uint32_t* site) const {
    if (ta.kind != OpKind::TargetAdd || ta.n_in != 1) return false;
    const ValueId x = m_.in(ta, 0);
    if (!scalar_f64(x) || uses_[x.v] != 1 || def_pos_[x.v] < 0) return false;
    const Op& call = m_.ops[def_op_[x.v]];
    if (call.kind != OpKind::CallKernel ||
        call.sub != (uint16_t)KernelCall::Forward || call.n_out != 1)
      return false;
    const KernelSite& s = m_.sites[call.aux];
    if (!has_op_trait(s.opcode, op_trait::kMergeableAnyDensity) ||
        has_int_groups(s.opcode) || s.udata || s.stateful ||
        s.dyn_lengths != 0 || DensityMode::of(s.variant).elementwise)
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
    *site = call.aux;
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
  bool barrier(uint32_t oi) const {
    const Op& op = m_.ops[oi];
    if (observable(op)) return true;
    bool found = false;
    for (uint16_t k = 0; k < op.n_regions; ++k)
      walk(m_, op.first_region + k, [&](uint32_t x) {
        const Op& inner = m_.ops[x];
        if (inner.kind == OpKind::TargetAdd || observable(inner)) found = true;
      });
    return found;
  }

  std::vector<Run> find_runs() const {
    // pass_sum_density_runs's depth: the longest chain of body ops that
    // leads to an op. A term that a value carried from trip to trip reaches
    // is deeper on every trip, so a recurrence does not form a run.
    std::vector<int64_t> depth(body_ops_.size(), 0);
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const Op& op = m_.ops[body_ops_[p]];
      int64_t d = 0;
      for (int k = 0; k < op.n_in; ++k) {
        const int32_t q = def_pos_[m_.in(op, k).v];
        if (q >= 0) d = std::max(d, depth[(size_t)q] + 1);
      }
      depth[p] = d;
    }
    std::vector<Run> runs;
    Run cur;
    int64_t cur_depth = 0;
    const auto close = [&] {
      if ((int64_t)cur.at.size() > kPlainSumMax && cur.at.size() <= kMaxLanes)
        runs.push_back(cur);
      cur = Run{};
    };
    for (size_t p = 0; p < body_ops_.size(); ++p) {
      const Op& op = m_.ops[body_ops_[p]];
      if (op.kind == OpKind::TargetAdd) {
        uint32_t site = 0;
        if (!density_term(op, &site)) {
          close();
          continue;
        }
        const int64_t d = depth[(size_t)def_pos_[m_.in(op, 0).v]];
        if (!cur.at.empty() && (!same_call(cur.site, site) || cur_depth != d))
          close();
        if (cur.at.empty()) cur.site = site;
        cur_depth = d;
        cur.at.push_back(p);
      } else if (barrier(body_ops_[p])) {
        close();
      }
    }
    close();
    return runs;
  }

  const Op* def(ValueId v) const {
    return def_op_[v.v] == kNone ? nullptr : &m_.ops[def_op_[v.v]];
  }

  bool const_scalar(ValueId v, double* x) const {
    const Op* op = def(v);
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

  // A number for each value that names its value: values with one number
  // are the same pure op of values with one number (or one constant), so
  // they are equal. A value of any other op is its own number.
  uint32_t number(ValueId v, int depth = 0) {
    if (numbers_.size() < m_.types.size())
      numbers_.resize(m_.types.size(), kUnset);
    uint32_t& slot = numbers_[v.v];
    if (slot != kUnset) return slot;
    const Type& t = m_.type(v);
    std::vector<int64_t> key{(int64_t)t.elem, t.rank, t.layout,
                             (int64_t)(t.flags & kStaticVar),
                             (int64_t)t.size_class};
    for (int k = 0; k < 4; ++k) key.push_back(t.dims[(size_t)k]);
    const Op* op = def(v);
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
        default:
          itself();
      }
    }
    const auto it = names_.emplace(std::move(key), (uint32_t)names_.size());
    return numbers_[v.v] = it.first->second;
  }

  Lanes leaf(const std::vector<ValueId>& xs) {
    ++leaves_;
    if (!strict_) {
      // Lanes that compute few distinct values: each once, then a gather.
      std::unordered_map<uint32_t, int32_t> rep;
      std::vector<ValueId> reps;
      std::vector<int32_t> which;
      for (ValueId x : xs) {
        const uint32_t k = number(x);
        if (k == kNone) break;
        const auto it = rep.emplace(k, (int32_t)reps.size());
        if (it.second) reps.push_back(x);
        which.push_back(it.first->second);
      }
      if (which.size() == xs.size() && reps.size() * 2 <= xs.size()) {
        if (reps.size() == 1) return Lanes{reps[0], true};
        const ValueId distinct = b_.concat(reps);
        return Lanes{b_.gather(distinct, b_.constant_ivec(which)), false};
      }
    }
    return Lanes{b_.concat(xs), false};
  }

  // The lanes' elements of one container, when every lane is an Extract of
  // it at constant indices.
  bool extract_lanes(const std::vector<ValueId>& xs, Lanes* out) {
    const Op* first = def(xs[0]);
    if (!first || first->kind != OpKind::Extract || def_pos_[xs[0].v] < 0)
      return false;
    ValueId base = m_.in(*first, 0);
    const Type bt = m_.type(base);
    if (!indexable(bt) || first->n_in != 1 + bt.rank) return false;
    std::vector<int32_t> idx;
    idx.reserve(xs.size());
    for (ValueId x : xs) {
      const Op* op = def(x);
      int32_t i;
      if (!op || op->kind != OpKind::Extract || def_pos_[x.v] < 0 ||
          m_.in(*op, 0) != base || op->n_in != first->n_in ||
          !linear_index(*op, 1, bt, &i))
        return false;
      idx.push_back(i);
    }
    const int64_t n = (int64_t)idx.size();
    bool same = true;
    for (int64_t k = 1; k < n; ++k) same &= idx[(size_t)k] == idx[0];
    if (same && !strict_) {
      // One element, read once: the first lane's own read.
      *out = Lanes{xs[0], true};
      return true;
    }
    ++gathers_;
    // A gather of a gather by constant indices reads the first gather's
    // source once. Strict keeps the two steps, whose pullbacks add the
    // adjoints of repeated indices in their own order.
    if (!strict_)
      if (const Op* g = def(base))
        if (g->kind == OpKind::Gather && g->law == 0 && g->n_in == 2)
          if (const Op* c = def(m_.in(*g, 1)))
            if (c->kind == OpKind::Const &&
                m_.type(m_.in(*g, 1)).size() == bt.size()) {
              const ValueId src = m_.in(*g, 0);
              const int64_t src_len = m_.type(src).size();
              bool ok = m_.type(src).size_class == SizeClass::Static &&
                        m_.type(src).elem == Elem::F64;
              std::vector<int32_t> composed;
              for (int32_t i : idx) {
                const double j = m_.pool[c->aux + (uint32_t)i];
                ok &= j >= 0 && j < (double)src_len;
                composed.push_back((int32_t)j);
              }
              if (ok) {
                base = src;
                idx = std::move(composed);
              }
            }
    const Type st = m_.type(base);
    bool run = true;
    for (int64_t k = 1; k < n; ++k) run &= idx[(size_t)k] == idx[0] + k;
    if (run && idx[0] == 0 && st.rank == 1 && st.dims[0] == n) {
      *out = Lanes{base, false};
      return true;
    }
    if (!strict_) {
      const auto hit = gather_memo_.find({base.v, idx});
      if (hit != gather_memo_.end()) {
        *out = Lanes{hit->second, false};
        return true;
      }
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
    if (!strict_) gather_memo_.emplace(std::make_pair(base.v, idx), v);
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
    // Copies: emitting ops below may move m_.ops.
    const Op* first_def = def(xs[0]);
    if (!first_def) return leaf(xs);
    const Op first_op = *first_def;
    const Op* const first = &first_op;
    if (depth >= kMaxDepth || def_pos_[xs[0].v] < 0 || first->n_out != 1 ||
        first->n_regions != 0 ||
        (first->kind != OpKind::Unary && first->kind != OpKind::Binary &&
         first->kind != OpKind::Ternary))
      return leaf(xs);
    // Every lane must be the same op, and read only here: a lane value with
    // another reader would be computed twice.
    for (ValueId x : xs) {
      const Op* op = def(x);
      if (!op || def_pos_[x.v] < 0 || uses_[x.v] != 1 ||
          op->kind != first->kind || op->sub != first->sub ||
          op->aux != first->aux || op->law != first->law ||
          op->flags != first->flags || op->n_in != first->n_in)
        return leaf(xs);
      for (int k = 0; k < op->n_in; ++k)
        if (m_.type(m_.in(*op, k)).size() != 1) return leaf(xs);
    }
    if (first->kind == OpKind::Binary) {
      const BinaryOp bop = (BinaryOp)first->sub;
      if (bop >= BinaryOp::IAdd && bop <= BinaryOp::TripCount) return leaf(xs);
    }
    if (first->kind == OpKind::Unary) {
      const UnaryOp uop = (UnaryOp)first->sub;
      if (uop == UnaryOp::INeg || uop == UnaryOp::Not || uop == UnaryOp::IAbs)
        return leaf(xs);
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
      // The same op of the same values in every lane. Strict keeps each
      // lane's copy, which has its own adjoint.
      if (strict_) return leaf(xs);
      return Lanes{xs[0], true};
    }
    // Strict: a value that every lane reads gets its adjoint from each lane
    // in turn, which a vector op would add in another order.
    if (strict_)
      for (const Lanes& a : args)
        if (a.invariant && m_.type(a.v).has(kStaticVar)) return leaf(xs);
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

  bool emit(const Run& run) {
    const size_t n = run.at.size();
    // Copies: emitting ops and sites below may move m_.ops and m_.sites.
    std::vector<Op> calls;
    for (size_t p : run.at)
      calls.push_back(*def(m_.in(m_.ops[body_ops_[p]], 0)));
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
    const ValueId lp = b_.call_kernel(at, ins, {Type::scalar()})[0];
    m_.types[lp.v].flags = (uint8_t)(flags & kStaticVar);
    const uint8_t last_flags = m_.ops[body_ops_[run.at.back()]].flags;
    b_.emit(OpKind::TargetAdd, 0, {lp}, {}, 0, 0, last_flags);
    return true;
  }

  Module& m_;
  uint32_t fn_;
  uint32_t body_;
  bool strict_;
  Builder b_;
  bool trace_ = false;
  std::vector<uint32_t> body_ops_;
  std::vector<uint32_t> def_op_;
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

int pass_reroll_densities(Module& m, uint32_t fn_idx, FpMode mode) {
  if (m.functions[fn_idx].body == kNone) return 0;
  Reroller r(m, fn_idx, mode);
  const int runs = r.run();
  if (runs) pass_dce_and_cleanup(m, fn_idx);
  return runs;
}

}  // namespace ir
}  // namespace stanli
