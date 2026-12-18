// StanLIR passes on target sums and densities: splitting and summing
// target terms, folding loops whose terms the data decide, compensated
// sums, and the rewrites of gather and elementwise kernels. The rules that
// every pass follows are at the top of stanlir_passes.cpp.
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>
#include "stanlir_passes_internal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

using namespace pass_detail;

namespace {
using std::vector;
}  // namespace

// ---------------------------------------------------------------------------
// Passes

void pass_split_target_sums(Module& m, uint32_t fn_idx, const PassOptions&,
                            PassStats* stats) {
  // Repeated terms of one region.
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    std::unordered_map<uint32_t, vector<size_t>> at;
    const vector<OpId>& ops = m.region(r).ops;
    for (size_t p = 0; p < ops.size(); ++p) {
      const Op op = m.op(ops[p]);
      if (op.kind == OpKind::TargetAdd && op.n_in == 1 && f64(m, m.in(op, 0)))
        at[m.in(op, 0).v].push_back(p);
    }
    std::unordered_map<size_t, vector<OpId>> replace;
    std::unordered_set<size_t> gone;
    for (const auto& e : at) {
      if (e.second.size() < 2) continue;
      const ValueId v{e.first};
      const double k = (double)e.second.size();
      const auto kc = new_const(m, Type::scalar(), &k);
      Type pt = m.type(v);
      pt.flags = (uint8_t)(pt.flags & kStaticVar);
      const ValueId prod = add_value(m, pt);
      const OpId mul = add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Mul,
                              {v, kc.second}, {prod});
      const OpId first = ops[e.second[0]];
      const OpId ta =
          add_op(m, OpKind::TargetAdd, 0, {prod}, {}, 0, 0, m.op(first).flags);
      replace[e.second[0]] = {kc.first, mul, ta};
      for (size_t q = 1; q < e.second.size(); ++q) gone.insert(e.second[q]);
      if (stats) stats->target_terms_scaled += (int)e.second.size() - 1;
    }
    if (replace.empty()) continue;
    vector<OpId> out;
    for (size_t p = 0; p < ops.size(); ++p) {
      if (gone.count(p)) continue;
      const auto it = replace.find(p);
      if (it == replace.end())
        out.push_back(ops[p]);
      else
        out.insert(out.end(), it->second.begin(), it->second.end());
    }
    m.region(r).ops = std::move(out);
  }
}

int pass_sum_density_runs(Module& m, uint32_t fn_idx, PassStats* stats) {
  const RegionId body = m.functions[fn_idx].body;
  const FnInfo I = analyze(m, fn_idx);
  // The density call that defines a TargetAdd's term, when the term is a
  // scalar that only that TargetAdd reads.
  const auto density_term = [&](const Op& ta, uint32_t* site) {
    if (ta.kind != OpKind::TargetAdd || ta.n_in != 1) return false;
    const ValueId x = m.in(ta, 0);
    if (len(m, x) != 1 || !f64(m, x) || I.n_uses(x) != 1) return false;
    const OpId d = I.def(x);
    if (!d.valid() || I.op_region[d.v] != body) return false;
    const Op call = m.op(d);
    if (call.kind != OpKind::CallKernel || call.n_out != 1) return false;
    if (!has_op_trait(m.sites[call.aux].opcode, op_trait::kMergeableAnyDensity))
      return false;
    *site = call.aux;
    return true;
  };
  const auto same_kernel = [&](uint32_t a, uint32_t b) {
    return m.sites[a].opcode == m.sites[b].opcode &&
           m.sites[a].variant == m.sites[b].variant;
  };
  const auto adds_to_target = [&](OpId oi) {
    bool found = false;
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_regions; ++k)
      walk_region(m, op.region_id(k), [&](OpId x, RegionId) {
        if (m.op(x).kind == OpKind::TargetAdd) found = true;
      });
    return found;
  };
  const vector<OpId> ops = m.region(body).ops;
  // The longest chain of body ops that leads to each op. The trips of a loop
  // that a vector call could stand for compute their terms the same way, so
  // the terms are equally deep; a term that a value carried from trip to
  // trip reaches is deeper on every trip.
  std::unordered_map<uint32_t, int64_t> depth;
  for (OpId oi : ops) {
    int64_t d = 0;
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      const auto it = depth.find(I.def(m.in(op, k)).v);
      if (it != depth.end()) d = std::max(d, it->second + 1);
    }
    depth[oi.v] = d;
  }
  // Runs of TargetAdds, by position in the body, and their terms.
  struct Run {
    vector<size_t> at;
    vector<ValueId> terms;
    uint32_t site = 0;
    int64_t depth = 0;
  };
  vector<Run> runs;
  Run cur;
  const auto close = [&] {
    if ((int64_t)cur.terms.size() > kPlainSumMax) runs.push_back(cur);
    cur = Run{};
  };
  for (size_t p = 0; p < ops.size(); ++p) {
    const Op op = m.op(ops[p]);
    if (op.kind == OpKind::TargetAdd) {
      uint32_t site = 0;
      if (!density_term(op, &site)) {
        close();
        continue;
      }
      const int64_t d = depth[I.def(m.in(op, 0)).v];
      if (!cur.terms.empty() &&
          (!same_kernel(cur.site, site) || cur.depth != d))
        close();
      cur.site = site;
      cur.depth = d;
      cur.at.push_back(p);
      cur.terms.push_back(m.in(op, 0));
    } else if (op.n_regions && adds_to_target(ops[p])) {
      close();
    }
  }
  close();
  if (runs.empty()) return 0;
  std::unordered_map<size_t, vector<OpId>> replace;
  std::unordered_set<size_t> gone;
  for (const Run& run : runs) {
    uint8_t flags = 0;
    for (ValueId t : run.terms)
      flags |= (uint8_t)(m.type(t).flags & kStaticVar);
    Type st = Type::scalar();
    st.flags = flags;
    vector<OpId> emitted;
    const double zero = 0.0;
    const auto zc = new_const(m, Type::scalar(), &zero);
    emitted.push_back(zc.first);
    const auto add = [&](ValueId a, ValueId b) {
      const ValueId out = add_value(m, st);
      emitted.push_back(
          add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Add, {a, b}, {out}));
      return out;
    };
    const auto term = [&](int64_t i) { return run.terms[(size_t)i]; };
    // pairwise_sum (pairwise_sum.hpp), op for op.
    std::function<ValueId(int64_t, int64_t)> pairwise = [&](int64_t b,
                                                            int64_t e) {
      const int64_t n = e - b;
      const auto blocks = [&](int nb) {
        vector<int64_t> start((size_t)nb + 1);
        start[0] = b;
        start[(size_t)nb] = e;
        for (int step = nb; step > 1; step /= 2)
          for (int j = 0; j < nb; j += step)
            start[(size_t)(j + step / 2)] =
                start[(size_t)j] +
                (start[(size_t)(j + step)] - start[(size_t)j]) / 2;
        const int64_t mm = n / nb;
        vector<ValueId> sum((size_t)nb, zc.second);
        for (int64_t t = 0; t < mm; ++t)
          for (int j = 0; j < nb; ++j)
            sum[(size_t)j] = add(sum[(size_t)j], term(start[(size_t)j] + t));
        for (int j = 0; j < nb; ++j)
          if (start[(size_t)j] + mm < start[(size_t)j + 1])
            sum[(size_t)j] = add(sum[(size_t)j], term(start[(size_t)j] + mm));
        for (int width = nb; width > 1; width /= 2)
          for (int j = 0; j < width / 2; ++j)
            sum[(size_t)j] =
                add(sum[(size_t)(2 * j)], sum[(size_t)(2 * j + 1)]);
        return sum[0];
      };
      if (n <= kPairwiseBlock) {
        ValueId acc = zc.second;
        for (int64_t i = b; i < e; ++i) acc = add(acc, term(i));
        return acc;
      }
      if (n <= 2 * kPairwiseBlock) return blocks(2);
      if (n <= 4 * kPairwiseBlock && n / 2 > kPairwiseBlock) return blocks(4);
      if (n <= 8 * kPairwiseBlock && n / 4 > kPairwiseBlock) return blocks(8);
      const int64_t mid = b + n / 2;
      const ValueId lo = pairwise(b, mid);
      const ValueId hi = pairwise(mid, e);
      return add(lo, hi);
    };
    const ValueId total = pairwise(0, (int64_t)run.terms.size());
    const OpId last = ops[run.at.back()];
    emitted.push_back(
        add_op(m, OpKind::TargetAdd, 0, {total}, {}, 0, 0, m.op(last).flags));
    for (size_t k = 0; k + 1 < run.at.size(); ++k) gone.insert(run.at[k]);
    replace[run.at.back()] = std::move(emitted);
    if (stats) stats->target_terms_summed += (int)run.terms.size();
  }
  vector<OpId> out;
  for (size_t p = 0; p < ops.size(); ++p) {
    if (gone.count(p)) continue;
    const auto it = replace.find(p);
    if (it == replace.end())
      out.push_back(ops[p]);
    else
      out.insert(out.end(), it->second.begin(), it->second.end());
  }
  m.region(body).ops = std::move(out);
  return (int)runs.size();
}

void pass_fuse_gp_diagonal_updates(Module& m, uint32_t fn_idx,
                                   PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> drop(m.num_ops(), 0);
  // op -> ops to emit in its place (the fused kernel, maybe a constant).
  std::unordered_map<uint32_t, vector<OpId>> replace;
  Remap rm;
  int fused = 0;
  // `j` is the jitter if it is a scalar F64 that the kernel at `ki` can
  // read: defined before it, or a constant that can be cloned before it.
  // Returns the value to pass (kNone: unusable) and appends a clone op.
  auto jitter_for = [&](ValueId j, OpId ki, vector<OpId>& pre) {
    if (len(m, j) != 1 || !f64(m, j)) return ValueId{};
    const OpId d = I.def(j);
    const RegionId kr = I.op_region[ki.v];
    if (!d.valid()) {
      // A parameter or a region argument of an enclosing region.
      const RegionId r = I.region_of(j);
      if (r.valid() && I.within(kr, r)) return j;
      return ValueId{};
    }
    const RegionId jr = I.op_region[d.v];
    if (jr == kr ? I.op_pos[d.v] < I.op_pos[ki.v]
                 : (I.within(kr, jr) && jr != kr))
      return j;
    const Op dop = m.op(d);
    if (dop.kind == OpKind::Const) {
      const auto c = new_const(m, m.type(j), m.pool.data() + dop.aux);
      pre.push_back(c.first);
      return c.second;
    }
    return ValueId{};
  };
  for (OpId ki : I.ops) {
    const Op kop = m.op(ki);
    if (kop.kind != OpKind::CallKernel || kop.n_out != 1 ||
        (KernelCall)kop.sub != KernelCall::Forward)
      continue;
    const KernelSite& site = m.sites[kop.aux];
    if (site.opcode != OP_GP_COV) continue;
    const GpCovMode mode = GpCovMode::of(site.variant);
    if (mode.cross || kop.n_in != gp_cov_jitter_input(mode.family) ||
        site.idata.size() != 2 || site.idata[0] <= 0)
      continue;
    const int64_t n = site.idata[0];
    const ValueId k0 = m.out(kop, 0);
    const Type kt = m.type(k0);
    if (kt.size() != n * n) continue;
    // The scalar s added to element (d, d) by Add(Extract(c, d), s): read
    // and add are checked; returns the add's other operand.
    auto diag_add = [&](const Op& add, ValueId read, ValueId* other) {
      if (add.kind != OpKind::Binary || (BinaryOp)add.sub != BinaryOp::Add ||
          add.n_in != 2)
        return false;
      if (m.in(add, 0) == read)
        *other = m.in(add, 1);
      else if (m.in(add, 1) == read)
        *other = m.in(add, 0);
      else
        return false;
      return len(m, m.out(add, 0)) == 1 && I.n_uses(read) == 1 &&
             I.n_uses(m.out(add, 0)) == 1;
    };
    // One jitter: the same value, or constants with the same bits.
    auto same_scalar = [&](ValueId a, ValueId b) {
      double x, y;
      return a == b ||
             (const_scalar(m, I, a, &x) && const_scalar(m, I, b, &y) &&
              bits_of(x) == bits_of(y) && m.type(a).elem == m.type(b).elem);
    };
    ValueId jitter{}, result{};
    vector<OpId> chain_ops;
    // Pattern 1: an unrolled chain in the kernel's region.
    {
      ValueId cur = k0;
      bool ok = true;
      vector<OpId> ops;
      for (int64_t d = 0; ok && d < n; ++d) {
        if (I.n_uses(cur) != 2) {
          ok = false;
          break;
        }
        OpId ri{}, wi{};
        for (const auto& u : I.users[cur.v]) {
          const Op x = m.op(u.first);
          if (x.kind == OpKind::Extract && u.second == 0)
            ri = u.first;
          else if (single_element_insert(m, x) && u.second == 0)
            wi = u.first;
        }
        if (!ri.valid() || !wi.valid() ||
            I.op_region[ri.v] != I.op_region[ki.v] ||
            I.op_region[wi.v] != I.op_region[ki.v]) {
          ok = false;
          break;
        }
        const Op rd = m.op(ri);
        const Op wr = m.op(wi);
        const int64_t want = d * (n + 1);
        if (const_flat_index(m, I, rd, 1, rd.n_in - 1, kt) != want ||
            const_flat_index(m, I, wr, 1, wr.n_in - 2, kt) != want) {
          ok = false;
          break;
        }
        const ValueId sum = m.in(wr, wr.n_in - 1);
        const OpId ai = I.def(sum);
        ValueId other;
        if (!ai.valid() || !diag_add(m.op(ai), m.out(rd, 0), &other) ||
            (jitter.valid() && !same_scalar(other, jitter))) {
          ok = false;
          break;
        }
        jitter = other;
        ops.push_back(ri);
        ops.push_back(ai);
        ops.push_back(wi);
        cur = m.out(wr, 0);
      }
      if (ok) {
        result = cur;
        chain_ops = std::move(ops);
      } else {
        jitter = ValueId{};
      }
    }
    // Pattern 2: for (i in lo:hi) K[i, i] = K[i, i] + s.
    OpId loop{};
    if (!result.valid() && I.n_uses(k0) == 1 && I.users[k0.v].size() == 1) {
      const auto u = I.users[k0.v][0];
      const Op f = m.op(u.first);
      int64_t lo, hi;
      if (f.kind == OpKind::For && f.n_out == 1 && u.second == 2 &&
          for_bounds(m, I, f, &lo, &hi) && hi - lo + 1 == n &&
          m.region(f, 0).args.size() == 2) {
        const Region& body = m.region(f, 0);
        const ValueId c = body.args[1];
        const std::optional<Op> y = yield_of(m, body);
        bool ok = y && y->n_in == 1;
        OpId ri{}, ai{}, wi{};
        for (OpId oi : body.ops) {
          if (!ok) break;
          const Op x = m.op(oi);
          switch (x.kind) {
            case OpKind::Yield:
              break;
            case OpKind::Extract:
              ok = !ri.valid() && m.in(x, 0) == c;
              ri = oi;
              break;
            case OpKind::Insert:
              ok = !wi.valid() && single_element_insert(m, x) &&
                   m.in(x, 0) == c && m.in(*y, 0) == m.out(x, 0);
              wi = oi;
              break;
            case OpKind::Binary:
              if ((BinaryOp)x.sub == BinaryOp::Add && f64(m, m.out(x, 0))) {
                ok = !ai.valid();
                ai = oi;
              } else {
                const BinaryOp b = (BinaryOp)x.sub;
                ok = b == BinaryOp::IAdd || b == BinaryOp::ISub ||
                     b == BinaryOp::IMul;
              }
              break;
            case OpKind::Const:
            case OpKind::Copy:
              break;
            case OpKind::Unary:
              ok = (UnaryOp)x.sub == UnaryOp::INeg;
              break;
            case OpKind::Arg:
            case OpKind::Ternary:
            case OpKind::Cmp:
            case OpKind::Select:
            case OpKind::Cast:
            case OpKind::Gather:
            case OpKind::ScatterAdd:
            case OpKind::Broadcast:
            case OpKind::Reshape:
            case OpKind::Concat:
            case OpKind::Reduce:
            case OpKind::CallKernel:
            case OpKind::For:
            case OpKind::While:
            case OpKind::If:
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
            case OpKind::CheckIndex:
            case OpKind::DotRun:
            case OpKind::CustomVjp:
            case OpKind::Count_:
              ok = false;
              break;
          }
        }
        ValueId other;
        ok = ok && ri.valid() && ai.valid() && wi.valid() && I.n_uses(c) == 2 &&
             I.n_uses(m.out(m.op(wi), 0)) == 1;
        if (ok) {
          const Op wr = m.op(wi);
          const Op aop = m.op(ai);
          ok = diag_add(aop, m.out(m.op(ri), 0), &other) &&
               m.in(wr, wr.n_in - 1) == m.out(aop, 0);
        }
        if (ok) {
          // Both accesses select element (i - lo, i - lo).
          const Op rd = m.op(ri);
          const Op wr = m.op(wi);
          Affine ar, aw;
          ok = flat_index_affine(m, I, rd, 1, rd.n_in - 1, kt, &ar) &&
               flat_index_affine(m, I, wr, 1, wr.n_in - 2, kt, &aw) &&
               ar.iv == body.args[0].v && aw.iv == ar.iv && ar.coef == n + 1 &&
               aw.coef == ar.coef && aw.off == ar.off &&
               ar.coef * lo + ar.off == 0;
        }
        // The jitter must not change between trips: defined outside.
        if (ok && I.within(I.region_of(other), f.region_id(0))) ok = false;
        if (ok) {
          jitter = other;
          result = m.out(f, 0);
          loop = u.first;
        }
      }
    }
    if (!result.valid()) continue;
    vector<OpId> pre;
    const ValueId j = jitter_for(jitter, ki, pre);
    if (!j.valid()) continue;
    vector<int64_t> in_len = operand_lengths(m, kop);
    in_len.push_back(1);
    KernelSite s;
    if (!rebind(site, OP_GP_COV, site.variant, in_len, kt.size(), &s)) continue;
    const int jin = kop.n_in;
    s.adjoint_mask = (uint8_t)(s.adjoint_mask | (1u << jin));
    const uint32_t new_site = (uint32_t)m.sites.size();
    m.sites.push_back(std::move(s));
    vector<ValueId> ins = ins_of(m, m.op(ki));
    ins.push_back(j);
    set_ins(m, ki, ins);
    m.set_op_aux(ki, new_site);
    rm.set(result, k0);
    for (OpId c : chain_ops) drop[c.v] = 1;
    if (loop.valid()) drop[loop.v] = 1;
    if (!pre.empty()) {
      pre.push_back(ki);
      replace[ki.v] = std::move(pre);
    }
    ++fused;
  }
  if (!fused) return;
  if (!replace.empty()) {
    vector<RegionId> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      vector<OpId> ops;
      for (OpId oi : m.region(r).ops) {
        const auto it = replace.find(oi.v);
        if (it == replace.end())
          ops.push_back(oi);
        else
          ops.insert(ops.end(), it->second.begin(), it->second.end());
      }
      m.region(r).ops = std::move(ops);
    }
  }
  drop_ops(m, fn_idx, drop);
  apply_remap(m, fn_idx, rm);
  if (stats) stats->gp_diag_fused += fused;
}
namespace {
// Each trip's value of a data-only scalar op of a loop body, from the trip
// index `iv` (lo + t on trip t), constants, elements of constant and data
// containers at such indices, integer arithmetic, casts and comparisons.
// False when the op is not one of these or some trip's value is not
// defined (an index out of range, a cast that would throw).
bool trip_values(const Module& m, const FnInfo& I, const Op& op, ValueId iv,
                 int64_t lo, int64_t trip,
                 std::unordered_map<uint32_t, vector<double>>& known) {
  auto of = [&](ValueId v) -> const vector<double>* {
    const auto it = known.find(v.v);
    if (it != known.end()) return &it->second;
    vector<double> x((size_t)trip);
    double c;
    if (v == iv) {
      for (int64_t t = 0; t < trip; ++t) x[(size_t)t] = (double)(lo + t);
    } else if (const_scalar(m, I, v, &c)) {
      x.assign((size_t)trip, c);
    } else {
      return nullptr;
    }
    return &(known[v.v] = std::move(x));
  };
  auto table = [&](ValueId v) -> const double* {
    if (const double* p = const_data(m, I, v)) return p;
    const OpId d = I.def(v);
    if (!d.valid()) return nullptr;
    const Op dop = m.op(d);
    if (dop.kind != OpKind::Arg ||
        (int64_t)dop.aux + len(m, v) > (int64_t)m.data_pool.size())
      return nullptr;
    return m.data_pool.data() + dop.aux;
  };
  if (op.kind == OpKind::CheckIndex) {
    // Passes on every trip.
    const vector<double>* x = op.n_in == 1 ? of(m.in(op, 0)) : nullptr;
    return x && std::all_of(x->begin(), x->end(), [&](double i) {
             return i >= 1.0 && i <= (double)op.aux;
           });
  }
  // A constant container: a table that Extracts read.
  if (op.kind == OpKind::Const && op.n_out == 1 && len(m, m.out(op, 0)) != 1)
    return true;
  if (op.n_out != 1 || len(m, m.out(op, 0)) != 1 || (op.flags & kEffect))
    return false;
  vector<double> y((size_t)trip);
  switch (op.kind) {
    case OpKind::Const: {
      double c;
      if (!const_scalar(m, I, m.out(op, 0), &c)) return false;
      y.assign((size_t)trip, c);
      break;
    }
    case OpKind::Extract: {
      const ValueId x = m.in(op, 0);
      const double* p = table(x);
      const vector<double>* at = op.n_in == 2 ? of(m.in(op, 1)) : nullptr;
      if (!p || !at || m.type(x).rank > 1) return false;
      for (int64_t t = 0; t < trip; ++t) {
        const double j = (*at)[(size_t)t];
        if (!(j >= 0 && j < (double)len(m, x))) return false;
        y[(size_t)t] = p[(int64_t)j];
      }
      break;
    }
    case OpKind::Cast: {
      const vector<double>* a = of(m.in(op, 0));
      if (!a) return false;
      for (int64_t t = 0; t < trip; ++t) {
        const double v = (*a)[(size_t)t];
        switch ((CastOp)op.sub) {
          case CastOp::ToF64:
            y[(size_t)t] = v;
            break;
          case CastOp::ToI32:
            if (!(v >= (double)INT_MIN && v <= (double)INT_MAX)) return false;
            y[(size_t)t] = std::trunc(v);
            break;
          case CastOp::ToI1:
            y[(size_t)t] = v != 0 ? 1.0 : 0.0;
            break;
          default:
            return false;
        }
      }
      break;
    }
    case OpKind::Binary:
    case OpKind::Cmp: {
      const vector<double>* a = of(m.in(op, 0));
      const vector<double>* b = op.n_in == 2 ? of(m.in(op, 1)) : nullptr;
      if (!a || !b) return false;
      for (int64_t t = 0; t < trip; ++t) {
        const double u = (*a)[(size_t)t], w = (*b)[(size_t)t];
        double r;
        if (op.kind == OpKind::Cmp) {
          switch ((CmpOp)op.sub) {
            case CmpOp::Lt:
              r = u < w;
              break;
            case CmpOp::Le:
              r = u <= w;
              break;
            case CmpOp::Gt:
              r = u > w;
              break;
            case CmpOp::Ge:
              r = u >= w;
              break;
            case CmpOp::Eq:
              r = u == w;
              break;
            case CmpOp::Ne:
              r = u != w;
              break;
            default:
              return false;
          }
        } else {
          const int64_t i = (int64_t)u, j = (int64_t)w;
          int64_t z;
          switch ((BinaryOp)op.sub) {
            case BinaryOp::IAdd:
              z = i + j;
              break;
            case BinaryOp::ISub:
              z = i - j;
              break;
            case BinaryOp::IMul:
              z = i * j;
              break;
            default:
              return false;
          }
          if (!fits_i32(z)) return false;
          r = (double)z;
        }
        y[(size_t)t] = r;
      }
      break;
    }
    case OpKind::Arg:
    case OpKind::Unary:
    case OpKind::Ternary:
    case OpKind::Select:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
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
      return false;
  }
  known[m.out(op, 0).v] = std::move(y);
  return true;
}

// A loop of at most this many trips may evaluate its data-only ops for
// every trip in pass_hoist_counted_terms.
constexpr int64_t kCountedTripsMax = int64_t{1} << 16;
}  // namespace
namespace pass_detail {
// Default and Fast. A For loop with constant bounds and no carried values
// whose body computes data-only values (trip_values) and then adds one
// loop-invariant term to the target, alone or under an If on those values
// with an empty else branch, adds that term on the k trips where the
// condition holds, which the data decide. It becomes the term's ops, run
// once where the loop was, and one TargetAdd of k times the term: nothing
// when k is 0. The first trip that adds the term runs before anything
// else with an effect or that may throw (the data-only ops cannot fail on
// any trip), so the term's ops raise the error that the loop raised
// first. The term's adjoint is k, a whole number, as when the term
// phases of Cse merge k copies of a term, and pass_split_target_sums
// scales them. Returns the number of loops rewritten.
int hoist_counted_terms(Module& m, uint32_t fn_idx, PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, vector<OpId>> replace;
  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo, hi;
    if (loop.kind != OpKind::For || loop.n_out != 0 || loop.law != 0 ||
        !for_bounds(m, I, loop, &lo, &hi) || hi < lo ||
        hi - lo + 1 > kCountedTripsMax)
      continue;
    const int64_t trip = hi - lo + 1;
    const Region& body = m.region(loop, 0);
    if (body.args.size() != 1 || body.ops.empty()) continue;
    const ValueId iv = body.args[0];
    std::unordered_map<uint32_t, vector<double>> known;
    // Data-only ops first, then the term, alone or as the then branch of
    // an If on them whose else branch is empty.
    const vector<OpId>& bops = body.ops;
    size_t pos = 0;
    while (pos + 1 < bops.size() &&
           trip_values(m, I, m.op(bops[pos]), iv, lo, trip, known))
      ++pos;
    vector<double> taken((size_t)trip, 1.0);
    vector<OpId> tops(bops.begin() + (ptrdiff_t)pos, bops.end() - 1);
    const Op at = m.op(bops[pos]);
    if (pos + 2 == bops.size() && at.kind == OpKind::If && at.n_out == 0 &&
        at.n_regions == 2 && m.region(at, 1).ops.size() == 1) {
      const auto it = known.find(m.in(at, 0).v);
      if (it == known.end()) continue;
      taken = it->second;
      const vector<OpId>& then = m.region(at, 0).ops;
      if (then.empty() || m.op(then.back()).kind != OpKind::Yield ||
          m.op(then.back()).n_in != 0)
        continue;
      tops.assign(then.begin(), then.end() - 1);
    }
    if (m.op(bops.back()).kind != OpKind::Yield || m.op(bops.back()).n_in)
      continue;
    // The term's ops read only values from outside the loop and each
    // other, and end in its one TargetAdd.
    vector<OpId> moved;
    OpId target{};
    std::unordered_set<uint32_t> inside;
    bool ok = !tops.empty();
    for (OpId oi : tops) {
      const Op op = m.op(oi);
      if (target.valid() || op.n_regions) {
        ok = false;
        break;
      }
      for (int k = 0; ok && k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        const RegionId r = I.region_of(v);
        ok =
            inside.count(v.v) || (r.valid() && !I.within(r, loop.region_id(0)));
      }
      if (!ok) break;
      if (op.kind == OpKind::TargetAdd) {
        if (op.n_in != 1 || len(m, m.in(op, 0)) != 1) ok = false;
        target = oi;
        continue;
      }
      if (!pure_kind(m, op)) {
        ok = false;
        break;
      }
      for (int j = 0; j < op.n_out; ++j) inside.insert(m.out(op, j).v);
      moved.push_back(oi);
    }
    if (!ok || !target.valid()) continue;
    int64_t k = 0;
    for (double t : taken) k += t != 0;
    vector<OpId> ops;
    if (k > 0) {
      ops = moved;
      const Op top = m.op(target);
      const ValueId v = m.in(top, 0);
      if (k == 1) {
        ops.push_back(target);
      } else {
        const double kd = (double)k;
        const auto kc = new_const(m, Type::scalar(), &kd);
        Type pt = m.type(v);
        pt.flags = (uint8_t)(pt.flags & kStaticVar);
        const ValueId prod = add_value(m, pt);
        ops.push_back(kc.first);
        ops.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Mul,
                             {v, kc.second}, {prod}));
        ops.push_back(
            add_op(m, OpKind::TargetAdd, 0, {prod}, {}, 0, 0, top.flags));
      }
    }
    replace[li.v] = std::move(ops);
    if (stats) stats->target_terms_scaled += (int)std::max<int64_t>(k - 1, 0);
  }
  if (replace.empty()) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    for (OpId oi : m.region(r).ops) {
      const auto it = replace.find(oi.v);
      if (it == replace.end())
        ops.push_back(oi);
      else
        ops.insert(ops.end(), it->second.begin(), it->second.end());
    }
    m.region(r).ops = std::move(ops);
  }
  dead_code(m, fn_idx);
  return (int)replace.size();
}
}  // namespace pass_detail
namespace {
bool loop_body_safe_for_target_fold(const Module& m, RegionId r,
                                    bool top_level = true) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Yield) continue;
    if (op.kind == OpKind::TargetAdd) {
      if (!top_level) return false;
      continue;
    }
    if (op.kind == OpKind::While) return false;
    if (op.kind == OpKind::If) {
      if (op.law & kIfPushBit) return false;
      for (int k = 0; k < op.n_regions; ++k)
        if (!loop_body_safe_for_target_fold(m, op.region_id(k), false))
          return false;
      continue;
    }
    if (op.kind == OpKind::For) {
      if (op.law & (kForReverse | kLoopPushTrip)) return false;
      if (op.n_regions != 1 ||
          !loop_body_safe_for_target_fold(m, op.region_id(0), false))
        return false;
      continue;
    }
    if (!pure_kind(m, op) || (op.flags & kMayThrow) != 0) return false;
  }
  return true;
}

bool provably_finite(const Module& m, const FnInfo& I, ValueId v) {
  double c = 0.0;
  return const_scalar(m, I, v, &c) && std::isfinite(c);
}

// IEEE-754 exact overflow-immunity bound:
//   2^54 * 1e100 ~= 1.8e116 << 2^916 ~= 5.5e275 (= 0.5 * ULP(2^970 - ulp)).
// For ANY finite double v with |v| > 1.8e116, v +/- H == v BIT-FOR-BIT for any
// |H| <= 1e100 (zero perturbation -- impossible to cross the DBL_MAX overflow
// midpoint 2^970 or DBL_MAX). For ANY |v| <= 1.8e116, |v +/- H| <= 2e116 <<
// 2^970, so x + (v +/- H) is provably finite for every finite double x. Thus
// bounding every scaled/hoisted/peeled term to <= 1e100 guarantees ZERO
// finite-to-+/-Inf regressions on both residual reconstruction and target-order
// hoisting while preserving all real Stan density invariants (log/log1m/etc.).
static constexpr double kMaxSafeScaledAbs = 1e100;

bool provably_bounded_for_scale(const Module& m, const FnInfo& I, ValueId v,
                                double scale) {
  if (!std::isfinite(scale) || scale < 0.0) return false;
  if (scale == 0.0) return true;
  const double bound = derive_facts(m, I, v, kMaxAbs).max_abs;
  return std::isfinite(bound) && (bound * scale <= kMaxSafeScaledAbs);
}
}  // namespace
namespace pass_detail {
static double bounded_max_abs_rec(const Module& m, const FnInfo& I, ValueId v,
                                  int depth) {
  const double b = derive_facts(m, I, v, kMaxAbs).max_abs;
  if (std::isfinite(b)) return b;
  if (depth >= 8) return INFINITY;
  const OpId d_id = I.def(v);
  if (!d_id.valid()) return INFINITY;
  const Op op = m.op(d_id);
  if (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToF64 &&
      op.n_in == 1) {
    const Elem e = m.type(m.in(op, 0)).elem;
    if (e == Elem::I1) return 1.0;
    if (e == Elem::I32) return 2147483648.0;
  }
  if (op.kind == OpKind::Select && op.n_in == 3) {
    const double a = bounded_max_abs_rec(m, I, m.in(op, 1), depth + 1);
    const double c = bounded_max_abs_rec(m, I, m.in(op, 2), depth + 1);
    return (std::isfinite(a) && std::isfinite(c)) ? std::max(a, c) : INFINITY;
  }
  if (op.kind == OpKind::If && op.n_regions == 2) {
    int slot = -1;
    for (int j = 0; j < op.n_out; ++j)
      if (m.out(op, j) == v) slot = j;
    if (slot >= 0) {
      const auto y0 = yield_of(m, m.region(op.region_id(0)));
      const auto y1 = yield_of(m, m.region(op.region_id(1)));
      if (y0 && y1 && slot < y0->n_in && slot < y1->n_in) {
        const double a = bounded_max_abs_rec(m, I, m.in(*y0, slot), depth + 1);
        const double c = bounded_max_abs_rec(m, I, m.in(*y1, slot), depth + 1);
        return (std::isfinite(a) && std::isfinite(c)) ? std::max(a, c)
                                                      : INFINITY;
      }
    }
  }
  if (op.kind == OpKind::Unary && op.n_in == 1 &&
      ((UnaryOp)op.sub == UnaryOp::Neg || (UnaryOp)op.sub == UnaryOp::Fabs)) {
    return bounded_max_abs_rec(m, I, m.in(op, 0), depth + 1);
  }
  if (op.kind == OpKind::Binary && op.n_in == 2) {
    const auto bo = (BinaryOp)op.sub;
    if (bo == BinaryOp::Add || bo == BinaryOp::Sub) {
      const double a = bounded_max_abs_rec(m, I, m.in(op, 0), depth + 1);
      const double c = bounded_max_abs_rec(m, I, m.in(op, 1), depth + 1);
      return (std::isfinite(a) && std::isfinite(c)) ? (a + c) : INFINITY;
    }
    if (bo == BinaryOp::Mul) {
      const double a = bounded_max_abs_rec(m, I, m.in(op, 0), depth + 1);
      const double c = bounded_max_abs_rec(m, I, m.in(op, 1), depth + 1);
      return (std::isfinite(a) && std::isfinite(c)) ? (a * c) : INFINITY;
    }
    if (bo == BinaryOp::Fmin) {
      double hi = 0.0;
      if (const_scalar(m, I, m.in(op, 1), &hi) && std::isfinite(hi)) {
        const OpId a_id = I.def(m.in(op, 0));
        double lo = 0.0;
        if (a_id.valid() && m.op(a_id).kind == OpKind::Binary &&
            (BinaryOp)m.op(a_id).sub == BinaryOp::Fmax &&
            const_scalar(m, I, m.in(m.op(a_id), 1), &lo) && std::isfinite(lo))
          return std::max(std::abs(lo), std::abs(hi));
      }
    }
  }
  return INFINITY;
}

bool reduction_terms_reorder_safe(const Module& m, const FnInfo& I,
                                  const std::vector<ValueId>& terms,
                                  int64_t N) {
  if (N <= 1 || terms.empty()) return true;
  const double scale = (double)N * (double)terms.size();
  for (ValueId term : terms) {
    const double b = bounded_max_abs_rec(m, I, term, 0);
    if (!std::isfinite(b) || b * scale > kMaxSafeScaledAbs) return false;
  }
  return true;
}

int fold_loop_target_terms_once(Module& m, uint32_t fn_idx,
                                const PassOptions& /*opt*/, PassStats* stats,
                                const FnInfo& I, const StageMap& stage,
                                LoopDataSliceEvaluator& slice_ev) {
  static constexpr int64_t kMaxFoldTrips = int64_t{1} << 20;
  static constexpr size_t kMaxFlattenLeaves = 64;
  static constexpr size_t kMaxTreeVisits = 256;

  PrepEvalBudget& budget = slice_ev.budget();
  if (budget.eval_exhausted()) return 0;

  const RegionId fn_body = m.functions[fn_idx].body;

  enum class TreeNodeKind : uint8_t { Leaf, Add, Sub, Neg };
  struct TreeNode {
    TreeNodeKind kind = TreeNodeKind::Leaf;
    ValueId orig{};
    bool neg = false;
    int left = -1;
    int right = -1;
    bool folded = false;
  };
  struct HoistedTerm {
    bool is_const = false;
    ValueId inv{};
    double coeff = 0.0;
    uint8_t flags = kEffect;
    // True when this hoisted term is guaranteed to contribute with the same
    // sign of +/-Inf on trip 0 (Rules A/B/D, or the trip-0 branch of Rule C).
    // False for a Rule-C branch that only executes on a later trip (t > 0).
    bool active_on_trip0 = true;
    // When true, emit (+/-) BinaryOp::MultiplyLog(Const(coeff), inv) instead of
    // coeff * inv.
    bool is_lmultiply = false;
    bool neg_lmultiply = false;
  };
  struct TargetRewrite {
    OpId target_op{};
    uint8_t flags = kEffect;
    vector<TreeNode> tree;
  };
  struct LoopPlan {
    OpId loop_op{};
    RegionId body_r{};
    vector<HoistedTerm> hoisted;
    vector<TargetRewrite> target_rewrites;
    bool has_surviving_target = false;
    int folded_terms = 0;
  };

  using DataEvalSummary = LoopDataEvalSummary;

  vector<LoopPlan> plans;
  {
    for (OpId li : I.ops) {
      if (budget.eval_exhausted()) break;
      const Op loop = m.op(li);
      int64_t lo = 0, hi = -1;
      if (loop.kind != OpKind::For || loop.n_out != 0 ||
          (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
          loop.n_regions != 1 || !for_bounds(m, I, loop, &lo, &hi) || hi < lo)
        continue;
      const int64_t N = hi - lo + 1;
      if (N < 1 || N > kMaxFoldTrips) continue;
      const RegionId body_r = loop.region_id(0);
      const Region& body = m.region(body_r);
      if (body.args.size() != 1 || body.ops.empty()) continue;
      if (m.op(body.ops.back()).kind != OpKind::Yield ||
          m.op(body.ops.back()).n_in != 0)
        continue;
      if (!loop_body_safe_for_target_fold(m, body_r)) continue;

      int n_target_adds = 0;
      for (OpId oi : body.ops) {
        if (m.op(oi).kind == OpKind::TargetAdd) ++n_target_adds;
      }
      if (n_target_adds == 0) continue;

      const ValueId iv = body.args[0];
      const auto is_loop_inv = [&](ValueId v) -> bool {
        const RegionId r = I.region_of(v);
        return r.valid() && !I.within(r, body_r);
      };

      LoopPlan plan;
      plan.loop_op = li;
      plan.body_r = body_r;

      struct TargetEntry {
        OpId target_op{};
        uint8_t flags = kEffect;
        bool orig_unbounded = true;
        bool accepted = false;
        bool all_hoisted_finite = true;
        bool all_late_hoisted_finite = true;
        bool residual_unbounded = false;
        int local_folded = 0;
        vector<HoistedTerm> local_hoisted;
        vector<TreeNode> tree;
      };
      vector<TargetEntry> entries;

      const auto hoisted_term_finite = [&](const HoistedTerm& ht) -> bool {
        if (ht.is_const) return true;
        if (ht.is_lmultiply) {
          return prove_prop_at(m, I, li, ht.inv, ValProp::Finite) &&
                 prove_bound_at(m, I, li, ht.inv, /*is_lower=*/true, 0.0,
                                /*strict=*/ht.coeff != 0.0);
        }
        return provably_finite(m, I, ht.inv);
      };

      for (OpId oi : body.ops) {
        const Op op = m.op(oi);
        if (op.kind != OpKind::TargetAdd) continue;
        TargetEntry te;
        te.target_op = oi;
        te.flags = op.flags;
        if (op.n_in != 1) {
          entries.push_back(std::move(te));
          continue;
        }
        const ValueId root = m.in(op, 0);
        if (len(m, root) != 1 || !f64(m, root)) {
          entries.push_back(std::move(te));
          continue;
        }
        te.orig_unbounded = !provably_bounded_for_scale(m, I, root, (double)N);
        if (budget.eval_exhausted()) {
          entries.push_back(std::move(te));
          continue;
        }

        // Iteratively expand unconditional Add/Sub/Neg tree inside body_r;
        // stop at loop-invariant subexpressions and shared definitions
        // (matching pass_split_target_sums) with hard visit and leaf caps to
        // prevent deep unary chains or exponential SSA DAG blowup. Preserves
        // exact AST structure so un-folded residual terms are never regrouped.
        vector<TreeNode> tree;
        tree.push_back({TreeNodeKind::Leaf, root, false, -1, -1, false});
        vector<int> stack = {0};
        vector<int> leaf_indices;
        size_t leaf_count = 1;
        size_t visits = 0;
        bool expand_aborted = false;

        while (!stack.empty()) {
          const int idx = stack.back();
          stack.pop_back();
          if (++visits > kMaxTreeVisits) {
            expand_aborted = true;
            break;
          }
          const ValueId v = tree[(size_t)idx].orig;
          const bool neg = tree[(size_t)idx].neg;
          const bool is_root = (idx == 0);
          bool expanded = false;
          if (!is_loop_inv(v) && (is_root || I.n_uses(v) == 1)) {
            const OpId def_id = I.def(v);
            if (def_id.valid()) {
              const Op def = m.op(def_id);
              if (def.law == 0 && len(m, v) == 1 && f64(m, v)) {
                if (def.kind == OpKind::Binary && def.n_in == 2 &&
                    len(m, m.in(def, 0)) == 1 && len(m, m.in(def, 1)) == 1 &&
                    f64(m, m.in(def, 0)) && f64(m, m.in(def, 1)) &&
                    ((BinaryOp)def.sub == BinaryOp::Add ||
                     (BinaryOp)def.sub == BinaryOp::Sub)) {
                  if (leaf_count >= kMaxFlattenLeaves) {
                    expand_aborted = true;
                    break;
                  }
                  const bool is_sub = ((BinaryOp)def.sub == BinaryOp::Sub);
                  const int l_idx = (int)tree.size();
                  tree.push_back(
                      {TreeNodeKind::Leaf, m.in(def, 0), neg, -1, -1, false});
                  const int r_idx = (int)tree.size();
                  tree.push_back({TreeNodeKind::Leaf, m.in(def, 1),
                                  is_sub ? !neg : neg, -1, -1, false});
                  tree[(size_t)idx].kind =
                      is_sub ? TreeNodeKind::Sub : TreeNodeKind::Add;
                  tree[(size_t)idx].left = l_idx;
                  tree[(size_t)idx].right = r_idx;
                  ++leaf_count;
                  stack.push_back(r_idx);
                  stack.push_back(l_idx);
                  expanded = true;
                } else if (def.kind == OpKind::Unary &&
                           (UnaryOp)def.sub == UnaryOp::Neg && def.n_in == 1 &&
                           len(m, m.in(def, 0)) == 1 && f64(m, m.in(def, 0))) {
                  const int c_idx = (int)tree.size();
                  tree.push_back(
                      {TreeNodeKind::Leaf, m.in(def, 0), !neg, -1, -1, false});
                  tree[(size_t)idx].kind = TreeNodeKind::Neg;
                  tree[(size_t)idx].left = c_idx;
                  stack.push_back(c_idx);
                  expanded = true;
                }
              }
            }
          }
          if (!expanded) leaf_indices.push_back(idx);
        }
        if (expand_aborted) {
          entries.push_back(std::move(te));
          continue;
        }

        vector<HoistedTerm> local_hoisted;
        int local_folded = 0;

        for (int leaf_idx : leaf_indices) {
          TreeNode& leaf = tree[(size_t)leaf_idx];
          const ValueId t = leaf.orig;
          const bool neg = leaf.neg;

          // Rule A: +/- inv (loop-invariant) -> individual N * (+/- inv)
          // TargetAdd (never pre-combined in plain binary64 so a small
          // invariant such as +1 cannot round away against a large canceling
          // invariant such as 2^60 * cos(y)). Require
          // provably_bounded_for_scale in BOTH Default and Fast.
          if (is_loop_inv(t)) {
            if (provably_bounded_for_scale(
                    m, I, t, (double)N * (double)kMaxFlattenLeaves)) {
              double c = 0.0;
              if (const_scalar(m, I, t, &c)) {
                const double prod = (neg ? -(double)N : (double)N) * c;
                if (!(prod == 0.0 && !std::signbit(prod))) {
                  local_hoisted.push_back({true, {}, prod, op.flags, true});
                }
              } else {
                const double scale = neg ? -(double)N : (double)N;
                local_hoisted.push_back({false, t, scale, op.flags, true});
              }
              leaf.folded = true;
              ++local_folded;
              continue;
            }
          }

          const OpId def_id = I.def(t);
          if (def_id.valid()) {
            const Op def = m.op(def_id);

            // Rule B: +/- d(iv) * inv or +/- inv * d(iv) (direct Mul only;
            // never expands (y - mu)^2). Require finite data, finite sum and
            // sum_abs, and:
            //   - all_zero: inv provably finite (preserves 0 * Inf/NaN = NaN)
            //   - same_sign: (!any_zero || inv finite) and inv bounded for
            //     scaling by sum(|d[i]|) in both Default and Fast
            //   - mixed_sign (Fast only): inv provably finite and bounded for
            //     scaling by sum(|d[i]|) so no per-trip product or partial sum
            //     can overflow to +/-Inf.
            if (def.kind == OpKind::Binary &&
                (BinaryOp)def.sub == BinaryOp::Mul && def.law == 0 &&
                def.n_in == 2 && len(m, m.in(def, 0)) == 1 &&
                len(m, m.in(def, 1)) == 1 && f64(m, m.in(def, 0)) &&
                f64(m, m.in(def, 1))) {
              const ValueId a = m.in(def, 0), b = m.in(def, 1);
              const bool a_inv = is_loop_inv(a), b_inv = is_loop_inv(b);
              if (a_inv != b_inv) {
                const ValueId d_val = a_inv ? b : a;
                const ValueId inv = a_inv ? a : b;
                const DataEvalSummary ds =
                    slice_ev.eval_scalar_summary(d_val, body_r, iv, lo, N);
                const bool inv_finite = provably_finite(m, I, inv);
                const bool same_sign = !(ds.any_pos && ds.any_neg);
                const bool sign_safe =
                    inv_finite ? same_sign : (!ds.any_zero && same_sign);
                const bool bound_safe =
                    (ds.all_zero && inv_finite) ||
                    (std::isfinite(ds.sum_abs) &&
                     ds.sum_abs <= kMaxSafeScaledAbs &&
                     provably_bounded_for_scale(m, I, inv, ds.sum_abs));
                if (ds.ok && ds.all_finite && std::isfinite(ds.sum) &&
                    sign_safe && bound_safe) {
                  if (ds.all_zero) {
                    // Only reached when inv_finite is true: 0 * finite == 0.
                    leaf.folded = true;
                    ++local_folded;
                    continue;
                  }
                  if (ds.sum != 0.0 || ds.comp != 0.0) {
                    double hi_c = ds.sum;
                    double lo_c = std::isfinite(ds.comp) ? ds.comp : 0.0;
                    bool ok_split = true;
                    // If inv may be +/-Inf and hi_c/lo_c have opposite signs,
                    // shift hi_c by 1 ULP toward 0 so both non-zero parts share
                    // the same sign and cannot form (+Inf) + (-Inf) = NaN.
                    if (lo_c != 0.0 && !inv_finite && hi_c != 0.0 &&
                        std::signbit(lo_c) != std::signbit(hi_c)) {
                      const double hi2 = std::nextafter(hi_c, 0.0);
                      const double lo2 = (hi_c - hi2) + lo_c;
                      if (std::isfinite(hi2) && std::isfinite(lo2) &&
                          hi2 != 0.0 &&
                          std::signbit(hi2) == std::signbit(hi_c) &&
                          (lo2 == 0.0 ||
                           std::signbit(lo2) == std::signbit(hi_c))) {
                        hi_c = hi2;
                        lo_c = lo2;
                      } else {
                        ok_split = false;
                      }
                    }
                    if (ok_split) {
                      if (hi_c != 0.0) {
                        const double coeff = neg ? -hi_c : hi_c;
                        local_hoisted.push_back(
                            {false, inv, coeff, op.flags, true});
                      }
                      if (lo_c != 0.0) {
                        const double coeff = neg ? -lo_c : lo_c;
                        local_hoisted.push_back(
                            {false, inv, coeff, op.flags, true});
                      }
                      leaf.folded = true;
                      ++local_folded;
                      continue;
                    }
                  }
                }
              }
            }

            // Rule B2: +/- lmultiply(d(iv), inv) where d(iv) is pure
            // Stage::Data with finite same-sign values and inv is
            // loop-invariant. For any finite positive inv, |log(inv)| <= 750.0,
            // so |sum_d * log(inv)| <= sum(|d[i]|) * 750.0 <=
            // kMaxSafeScaledAbs. Preserves exact scalar std::log(inv) (0 ULP),
            // reverse-mode gradients (sum_d / inv), and all edge cases
            // (inv == 0, +inf, < 0, NaN, all-zero d, mixed zero/nonzero d).
            if (def.kind == OpKind::Binary &&
                (BinaryOp)def.sub == BinaryOp::MultiplyLog && def.law == 0 &&
                def.n_in == 2 && len(m, m.in(def, 0)) == 1 &&
                len(m, m.in(def, 1)) == 1 && f64(m, m.in(def, 0)) &&
                f64(m, m.in(def, 1))) {
              const ValueId a = m.in(def, 0), b = m.in(def, 1);
              if (!is_loop_inv(a) && is_loop_inv(b)) {
                const DataEvalSummary ds =
                    slice_ev.eval_scalar_summary(a, body_r, iv, lo, N);
                const bool same_sign = !(ds.any_pos && ds.any_neg);
                const bool bound_safe =
                    std::isfinite(ds.sum_abs) &&
                    ds.sum_abs <= (kMaxSafeScaledAbs / 750.0);
                if (ds.ok && ds.all_finite && std::isfinite(ds.sum) &&
                    same_sign && bound_safe) {
                  if (ds.all_zero) {
                    local_hoisted.push_back(
                        {false, b, 0.0, op.flags, true, true, neg});
                    leaf.folded = true;
                    ++local_folded;
                    continue;
                  }
                  if (ds.sum != 0.0 || ds.comp != 0.0) {
                    double hi_c = ds.sum;
                    double lo_c = std::isfinite(ds.comp) ? ds.comp : 0.0;
                    bool ok_split = true;
                    const bool inv_pos_finite =
                        prove_prop_at(m, I, li, b, ValProp::Finite) &&
                        prove_bound_at(m, I, li, b, /*is_lower=*/true, 0.0,
                                       /*strict=*/true);
                    if (lo_c != 0.0 && hi_c != 0.0 &&
                        std::signbit(lo_c) != std::signbit(hi_c)) {
                      const double hi2 = std::nextafter(hi_c, 0.0);
                      const double lo2 = (hi_c - hi2) + lo_c;
                      if (std::isfinite(hi2) && std::isfinite(lo2) &&
                          hi2 != 0.0 &&
                          std::signbit(hi2) == std::signbit(hi_c) &&
                          (lo2 == 0.0 ||
                           std::signbit(lo2) == std::signbit(hi_c))) {
                        hi_c = hi2;
                        lo_c = lo2;
                      } else {
                        ok_split = false;
                      }
                    }
                    if (ok_split) {
                      // If any d[i] == 0 and inv is not proven strictly
                      // positive & finite, keep one lmultiply(0.0, inv) to
                      // preserve 0 * log(+inf) = NaN and 0 / 0 = NaN gradient.
                      // Only terms active on trip 0 (ds.first_true for nonzero
                      // terms, !ds.first_true for the zero witness) bypass the
                      // late-nonfinite ordering guard.
                      if (ds.any_zero && !inv_pos_finite) {
                        local_hoisted.push_back({false, b, 0.0, op.flags,
                                                 !ds.first_true, true, neg});
                      }
                      if (hi_c != 0.0) {
                        local_hoisted.push_back({false, b, hi_c, op.flags,
                                                 ds.first_true, true, neg});
                      }
                      if (lo_c != 0.0) {
                        local_hoisted.push_back({false, b, lo_c, op.flags,
                                                 ds.first_true, true, neg});
                      }
                      leaf.folded = true;
                      ++local_folded;
                      continue;
                    }
                  }
                }
              }
            }

            // Rule C: Select(cond(iv), inv_t, inv_f) where cond is pure
            // Stage::Data and both arms are loop-invariant. Require each
            // emitted arm to be provably bounded for scaling by its trip count
            // in BOTH Default and Fast modes so neither arm scaling nor target
            // addition order can introduce Inf/NaN.
            if (def.kind == OpKind::Select && def.n_in == 3 &&
                len(m, m.in(def, 0)) == 1 && len(m, m.in(def, 1)) == 1 &&
                len(m, m.in(def, 2)) == 1 && f64(m, m.in(def, 1)) &&
                f64(m, m.in(def, 2)) && is_loop_inv(m.in(def, 1)) &&
                is_loop_inv(m.in(def, 2))) {
              const ValueId cond = m.in(def, 0);
              const ValueId inv_t = m.in(def, 1);
              const ValueId inv_f = m.in(def, 2);
              const DataEvalSummary cs =
                  slice_ev.eval_scalar_summary(cond, body_r, iv, lo, N);
              if (cs.ok) {
                const int64_t k_t = cs.true_count;
                const int64_t k_f = N - k_t;
                const bool c_safe =
                    (k_t == 0 ||
                     provably_bounded_for_scale(m, I, inv_t, (double)k_t)) &&
                    (k_f == 0 ||
                     provably_bounded_for_scale(m, I, inv_f, (double)k_f));
                if (c_safe) {
                  if (k_t > 0) {
                    const double scale = neg ? -(double)k_t : (double)k_t;
                    local_hoisted.push_back(
                        {false, inv_t, scale, op.flags, cs.first_true});
                  }
                  if (k_f > 0) {
                    const double scale = neg ? -(double)k_f : (double)k_f;
                    local_hoisted.push_back(
                        {false, inv_f, scale, op.flags, !cs.first_true});
                  }
                  leaf.folded = true;
                  ++local_folded;
                  continue;
                }
              }
            }
          }

          // Rule D: pure Stage::Data leaf +/- d(iv).
          if (stage.of(t).kind != Stage::Gradient) {
            const DataEvalSummary ds =
                slice_ev.eval_scalar_summary(t, body_r, iv, lo, N);
            const bool same_sign = !(ds.any_pos && ds.any_neg);
            const bool bound_safe =
                std::isfinite(ds.sum_abs) && ds.sum_abs <= kMaxSafeScaledAbs;
            if (ds.ok && ds.all_finite && std::isfinite(ds.sum) && same_sign &&
                bound_safe) {
              if (!ds.all_zero) {
                const double val = neg ? -ds.sum : ds.sum;
                local_hoisted.push_back({true, {}, val, op.flags, true});
                if (ds.comp != 0.0 && std::isfinite(ds.comp)) {
                  const double cval = neg ? -ds.comp : ds.comp;
                  local_hoisted.push_back({true, {}, cval, op.flags, true});
                }
              }
              leaf.folded = true;
              ++local_folded;
              continue;
            }
          }
        }

        if (local_folded > 0) {
          // If reconstructing the residual creates a brand-new Add/Sub op
          // (peeling a term from inside a nested Add/Sub such as
          // `(x + (y - d[i] * (-log(p)))) - x`), a potentially-infinite peeled
          // term (`-Inf` at `p = 0`) could unmask an overflowing residual
          // (`x + y = +Inf`), turning `-Inf` into `NaN`. Require every hoisted
          // term to be provably finite whenever residual reconstruction builds
          // a new Add/Sub op.
          bool creates_new_addsub = false;
          {
            const size_t nn = tree.size();
            vector<uint8_t> has_res(nn, 0);
            vector<uint8_t> modified(nn, 0);
            for (int idx = (int)nn - 1; idx >= 0; --idx) {
              const TreeNode& nd = tree[(size_t)idx];
              if (nd.kind == TreeNodeKind::Leaf) {
                has_res[(size_t)idx] = nd.folded ? 0 : 1;
                modified[(size_t)idx] = nd.folded ? 1 : 0;
              } else if (nd.kind == TreeNodeKind::Neg) {
                has_res[(size_t)idx] = has_res[(size_t)nd.left];
                modified[(size_t)idx] = modified[(size_t)nd.left];
              } else {
                const bool hl = has_res[(size_t)nd.left] != 0;
                const bool hr = has_res[(size_t)nd.right] != 0;
                const bool ml = modified[(size_t)nd.left] != 0;
                const bool mr = modified[(size_t)nd.right] != 0;
                has_res[(size_t)idx] = (hl || hr) ? 1 : 0;
                modified[(size_t)idx] = (ml || mr) ? 1 : 0;
                if (hl && hr && (ml || mr)) creates_new_addsub = true;
              }
            }
          }
          bool all_hoisted_finite = true;
          bool all_late_hoisted_finite = true;
          for (const HoistedTerm& ht : local_hoisted) {
            if (!hoisted_term_finite(ht)) {
              all_hoisted_finite = false;
              if (!ht.active_on_trip0) all_late_hoisted_finite = false;
            }
          }
          if (!creates_new_addsub || all_hoisted_finite) {
            bool res_unbounded = false;
            for (const TreeNode& nd : tree) {
              if (nd.kind == TreeNodeKind::Leaf && !nd.folded &&
                  !provably_bounded_for_scale(m, I, nd.orig, (double)N)) {
                res_unbounded = true;
                break;
              }
            }
            te.accepted = true;
            te.all_hoisted_finite = all_hoisted_finite;
            te.all_late_hoisted_finite = all_late_hoisted_finite;
            te.residual_unbounded = res_unbounded;
            te.local_folded = local_folded;
            te.local_hoisted = std::move(local_hoisted);
            te.tree = std::move(tree);
          }
        }
        entries.push_back(std::move(te));
      }

      // Cross-statement overflow/Inf ordering guard:
      // 1) A hoisted term that is not provably finite cannot be moved ahead of
      //    an earlier surviving unbounded TargetAdd (whose accumulation with
      //    target could overflow to +Inf before trip 0 reaches this TargetAdd,
      //    turning (+Inf) + (-Inf) = NaN into -Inf).
      // 2) A Rule-C branch that only executes on a later trip
      // (!active_on_trip0)
      //    and is not provably finite cannot be hoisted ahead of ANY surviving
      //    unbounded TargetAdd in the loop (since trip 0's unbounded residual
      //    could overflow target before the later trip adds +/-Inf).
      bool changed = true;
      while (changed) {
        changed = false;
        bool any_unbounded = false;
        for (const TargetEntry& te : entries) {
          if (te.accepted ? te.residual_unbounded : te.orig_unbounded) {
            any_unbounded = true;
            break;
          }
        }
        bool prior_unbounded = false;
        for (TargetEntry& te : entries) {
          if (te.accepted && ((prior_unbounded && !te.all_hoisted_finite) ||
                              (any_unbounded && !te.all_late_hoisted_finite))) {
            te.accepted = false;
            changed = true;
          }
          if (te.accepted ? te.residual_unbounded : te.orig_unbounded)
            prior_unbounded = true;
        }
        // Prevent opposite-sign B2 MultiplyLog pullbacks on the same active
        // invariant `inv` from overflowing to (+Inf) + (-Inf) = NaN when `inv`
        // is near DBL_MIN (where trip-by-trip cancellation stayed finite).
        std::unordered_map<uint32_t, uint8_t> active_lmult_signs;
        for (const TargetEntry& te : entries) {
          if (!te.accepted) continue;
          for (const HoistedTerm& ht : te.local_hoisted) {
            if (!ht.is_lmultiply || ht.coeff == 0.0 || !I.act(ht.inv)) continue;
            const bool pos = (ht.coeff > 0.0) != ht.neg_lmultiply;
            active_lmult_signs[ht.inv.v] |= pos ? 1u : 2u;
          }
        }
        for (TargetEntry& te : entries) {
          if (!te.accepted) continue;
          bool bad = false;
          for (const HoistedTerm& ht : te.local_hoisted) {
            if (ht.is_lmultiply && ht.coeff != 0.0 && I.act(ht.inv) &&
                active_lmult_signs[ht.inv.v] == 3u) {
              bad = true;
              break;
            }
          }
          if (bad) {
            te.accepted = false;
            changed = true;
          }
        }
      }

      for (TargetEntry& te : entries) {
        if (!te.accepted) {
          plan.has_surviving_target = true;
          continue;
        }
        for (const TreeNode& nd : te.tree) {
          if (nd.kind == TreeNodeKind::Leaf && !nd.folded) {
            plan.has_surviving_target = true;
            break;
          }
        }
        plan.folded_terms += te.local_folded;
        plan.hoisted.insert(plan.hoisted.end(), te.local_hoisted.begin(),
                            te.local_hoisted.end());
        plan.target_rewrites.push_back(
            {te.target_op, te.flags, std::move(te.tree)});
      }

      if (plan.folded_terms > 0) plans.push_back(std::move(plan));
    }
  }

  if (plans.empty()) return 0;
  slice_ev.reset();

  auto scalar_f64 = [](bool is_var) {
    Type t = Type::scalar(Elem::F64);
    t.flags = is_var ? kStaticVar : kData;
    return t;
  };
  auto is_var = [&](ValueId v) { return (m.type(v).flags & kStaticVar) != 0; };

  std::unordered_map<uint32_t, vector<OpId>> pre_loop_ops;
  std::unordered_map<uint32_t, vector<OpId>> replace_target;
  int total_folded = 0;

  bool needs_fn_comp = false;
  for (const LoopPlan& plan : plans) {
    if (plan.has_surviving_target || plan.hoisted.size() >= 2) {
      needs_fn_comp = true;
      break;
    }
  }
  const uint8_t fn_comp_flag = needs_fn_comp ? kCompensated : 0;

  for (const LoopPlan& plan : plans) {
    total_folded += plan.folded_terms;
    // When any loop in this function is partially folded or splits a
    // TargetAdd into >= 2 hoisted TargetAdds, mark ALL TargetAdds in the
    // function (pre-loop, hoisted, surviving loop, and post-loop) with
    // kCompensated so lp + lp_comp accumulates every target increment
    // symmetrically via compensated summation.
    vector<OpId> pre;
    for (const HoistedTerm& ht : plan.hoisted) {
      const uint8_t hflags = ht.flags | fn_comp_flag;
      if (ht.is_const) {
        const ValueId cv = add_value(m, scalar_f64(false));
        pre.push_back(const_op_for(m, cv, &ht.coeff));
        pre.push_back(add_op(m, OpKind::TargetAdd, 0, {cv}, {}, 0, 0, hflags));
        continue;
      }
      if (ht.is_lmultiply) {
        const ValueId cv = add_value(m, scalar_f64(false));
        pre.push_back(const_op_for(m, cv, &ht.coeff));
        const ValueId ml = add_value(m, scalar_f64(is_var(ht.inv)));
        pre.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::MultiplyLog,
                             {cv, ht.inv}, {ml}));
        ValueId term = ml;
        if (ht.neg_lmultiply) {
          const ValueId nv = add_value(m, scalar_f64(is_var(term)));
          pre.push_back(
              add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg, {term}, {nv}));
          term = nv;
        }
        pre.push_back(
            add_op(m, OpKind::TargetAdd, 0, {term}, {}, 0, 0, hflags));
        continue;
      }
      ValueId term = ht.inv;
      if (ht.coeff == -1.0) {
        const ValueId nv = add_value(m, scalar_f64(is_var(term)));
        pre.push_back(
            add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg, {term}, {nv}));
        term = nv;
      } else if (ht.coeff != 1.0) {
        const ValueId cv = add_value(m, scalar_f64(false));
        pre.push_back(const_op_for(m, cv, &ht.coeff));
        const ValueId pv = add_value(m, scalar_f64(is_var(term)));
        pre.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Mul,
                             {cv, term}, {pv}));
        term = pv;
      }
      pre.push_back(add_op(m, OpKind::TargetAdd, 0, {term}, {}, 0, 0, hflags));
    }
    pre_loop_ops.emplace(plan.loop_op.v, std::move(pre));

    for (const TargetRewrite& tr : plan.target_rewrites) {
      vector<OpId> seq;
      // Reconstruct the residual bottom-up (children always have higher
      // indices than their parent), preserving the exact original AST grouping
      // and reusing original SSA values for every untouched subtree.
      const size_t n_nodes = tr.tree.size();
      vector<ValueId> rebuilt(n_nodes);
      vector<uint8_t> has_val(n_nodes, 0);
      for (int idx = (int)n_nodes - 1; idx >= 0; --idx) {
        const TreeNode& node = tr.tree[(size_t)idx];
        if (node.kind == TreeNodeKind::Leaf) {
          if (!node.folded) {
            has_val[(size_t)idx] = 1;
            rebuilt[(size_t)idx] = node.orig;
          }
        } else if (node.kind == TreeNodeKind::Neg) {
          const int c = node.left;
          if (!has_val[(size_t)c]) continue;
          has_val[(size_t)idx] = 1;
          if (rebuilt[(size_t)c] == tr.tree[(size_t)c].orig) {
            rebuilt[(size_t)idx] = node.orig;
          } else {
            const ValueId nv =
                add_value(m, scalar_f64(is_var(rebuilt[(size_t)c])));
            seq.push_back(add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg,
                                 {rebuilt[(size_t)c]}, {nv}));
            rebuilt[(size_t)idx] = nv;
          }
        } else {
          const int l = node.left, r = node.right;
          const bool hl = has_val[(size_t)l] != 0;
          const bool hr = has_val[(size_t)r] != 0;
          if (!hl && !hr) continue;
          has_val[(size_t)idx] = 1;
          if (node.kind == TreeNodeKind::Add) {
            if (!hl) {
              rebuilt[(size_t)idx] = rebuilt[(size_t)r];
            } else if (!hr) {
              rebuilt[(size_t)idx] = rebuilt[(size_t)l];
            } else if (rebuilt[(size_t)l] == tr.tree[(size_t)l].orig &&
                       rebuilt[(size_t)r] == tr.tree[(size_t)r].orig) {
              rebuilt[(size_t)idx] = node.orig;
            } else {
              const ValueId lv = rebuilt[(size_t)l];
              const ValueId rv = rebuilt[(size_t)r];
              const ValueId nv =
                  add_value(m, scalar_f64(is_var(lv) || is_var(rv)));
              seq.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Add,
                                   {lv, rv}, {nv}));
              rebuilt[(size_t)idx] = nv;
            }
          } else {  // TreeNodeKind::Sub
            if (!hr) {
              rebuilt[(size_t)idx] = rebuilt[(size_t)l];
            } else if (!hl) {
              const ValueId rv = rebuilt[(size_t)r];
              const ValueId nv = add_value(m, scalar_f64(is_var(rv)));
              seq.push_back(
                  add_op(m, OpKind::Unary, (uint16_t)UnaryOp::Neg, {rv}, {nv}));
              rebuilt[(size_t)idx] = nv;
            } else if (rebuilt[(size_t)l] == tr.tree[(size_t)l].orig &&
                       rebuilt[(size_t)r] == tr.tree[(size_t)r].orig) {
              rebuilt[(size_t)idx] = node.orig;
            } else {
              const ValueId lv = rebuilt[(size_t)l];
              const ValueId rv = rebuilt[(size_t)r];
              const ValueId nv =
                  add_value(m, scalar_f64(is_var(lv) || is_var(rv)));
              seq.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::Sub,
                                   {lv, rv}, {nv}));
              rebuilt[(size_t)idx] = nv;
            }
          }
        }
      }
      if (has_val[0]) {
        seq.push_back(add_op(m, OpKind::TargetAdd, 0, {rebuilt[0]}, {}, 0, 0,
                             tr.flags | fn_comp_flag));
      }
      replace_target.emplace(tr.target_op.v, std::move(seq));
    }
  }

  vector<RegionId> regions;
  walk_regions(m, fn_body, [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    ops.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) {
      auto pit = pre_loop_ops.find(oi.v);
      if (pit != pre_loop_ops.end()) {
        ops.insert(ops.end(), pit->second.begin(), pit->second.end());
      }
      auto rit = replace_target.find(oi.v);
      if (rit != replace_target.end()) {
        ops.insert(ops.end(), rit->second.begin(), rit->second.end());
      } else {
        if (fn_comp_flag && m.op(oi).kind == OpKind::TargetAdd) {
          m.or_op_flags(oi, fn_comp_flag);
        }
        ops.push_back(oi);
      }
    }
    m.region(r).ops = std::move(ops);
  }

  if (stats) stats->target_terms_scaled += total_folded;
  return total_folded;
}

// Emits one Knuth TwoSum accumulation step: adds `term` into `(sum, comp)`,
// guarding non-finite `s` with Select(|s| < +inf, e, 0.0) so +/-inf and NaN
// propagate without turning `comp` into NaN and preserving exact 1.0 adjoint
// flow wrt `term`.
std::pair<ValueId, ValueId> emit_twosum_step(Builder& b, ValueId sum,
                                             ValueId comp, ValueId term) {
  const ValueId s = b.binary(BinaryOp::Add, sum, term);
  const ValueId v = b.binary(BinaryOp::Sub, s, sum);
  const ValueId e =
      b.binary(BinaryOp::Add,
               b.binary(BinaryOp::Sub, sum, b.binary(BinaryOp::Sub, s, v)),
               b.binary(BinaryOp::Sub, term, v));
  const ValueId fin =
      b.cmp(CmpOp::Lt, b.unary(UnaryOp::Fabs, s),
            b.constant(std::numeric_limits<double>::infinity()));
  const ValueId e_safe = b.select(fin, e, b.constant(0.0));
  const ValueId new_comp = b.binary(BinaryOp::Add, comp, e_safe);
  return {s, new_comp};
}

// Matches a 2-carried Knuth TwoSum scalar reduction For loop emitted by
// `emit_speculative_checked_block_loop` (or partitioned from one):
//   body.args = (iv, sum, comp), Yield(s, new_comp)
// where `s = sum + term`, `new_comp = comp + Select(|s| < +inf, e, 0.0)`,
// and neither `sum` nor `comp` has any other uses in the loop.
bool match_twosum_carried_loop(const Module& m, const FnInfo& I, const Op& loop,
                               RegionId body_r, ValueId* sum_arg,
                               ValueId* comp_arg, ValueId* term_out,
                               ValueId* y_sum_out, ValueId* y_comp_out) {
  if (loop.n_out != 2) return false;
  const Region& body = m.region(body_r);
  if (body.args.size() != 3 || body.ops.empty()) return false;
  const Op y_op = m.op(body.ops.back());
  if (y_op.kind != OpKind::Yield || y_op.n_in != 2) return false;

  const ValueId sum_v = body.args[1];
  const ValueId comp_v = body.args[2];
  if (len(m, sum_v) != 1 || !f64(m, sum_v) || len(m, comp_v) != 1 ||
      !f64(m, comp_v))
    return false;
  if (I.n_uses(comp_v) != 1 || I.n_uses(sum_v) != 3) return false;

  const ValueId y_sum = m.in(y_op, 0);
  const ValueId y_comp = m.in(y_op, 1);
  const OpId s_oi = I.def(y_sum);
  const OpId c_oi = I.def(y_comp);
  if (!s_oi.valid() || !c_oi.valid() || I.region_of(y_sum) != body_r ||
      I.region_of(y_comp) != body_r)
    return false;

  const Op s_op = m.op(s_oi);
  if (s_op.kind != OpKind::Binary || (BinaryOp)s_op.sub != BinaryOp::Add ||
      s_op.n_in != 2 || s_op.law != 0)
    return false;
  ValueId term{};
  if (m.in(s_op, 0) == sum_v)
    term = m.in(s_op, 1);
  else if (m.in(s_op, 1) == sum_v)
    term = m.in(s_op, 0);
  else
    return false;
  if (len(m, term) != 1 || !f64(m, term)) return false;

  const Op c_op = m.op(c_oi);
  if (c_op.kind != OpKind::Binary || (BinaryOp)c_op.sub != BinaryOp::Add ||
      c_op.n_in != 2 || c_op.law != 0)
    return false;
  ValueId e_safe{};
  if (m.in(c_op, 0) == comp_v)
    e_safe = m.in(c_op, 1);
  else if (m.in(c_op, 1) == comp_v)
    e_safe = m.in(c_op, 0);
  else
    return false;

  const OpId es_oi = I.def(e_safe);
  if (!es_oi.valid() || I.region_of(e_safe) != body_r) return false;
  const Op es_op = m.op(es_oi);
  if (es_op.kind != OpKind::Select || es_op.n_in != 3) return false;
  double zero_c = 1.0;
  if (!const_scalar(m, I, m.in(es_op, 2), &zero_c) || zero_c != 0.0)
    return false;

  // Verify `fin = Cmp(Lt, Unary(Fabs, y_sum), +inf)`.
  const OpId fin_oi = I.def(m.in(es_op, 0));
  if (!fin_oi.valid()) return false;
  const Op fin_op = m.op(fin_oi);
  if (fin_op.kind != OpKind::Cmp || (CmpOp)fin_op.sub != CmpOp::Lt ||
      fin_op.n_in != 2)
    return false;
  double inf_c = 0.0;
  if (!const_scalar(m, I, m.in(fin_op, 1), &inf_c) || !std::isinf(inf_c) ||
      inf_c < 0.0)
    return false;
  const OpId abs_oi = I.def(m.in(fin_op, 0));
  if (!abs_oi.valid()) return false;
  const Op abs_op = m.op(abs_oi);
  if (abs_op.kind != OpKind::Unary || (UnaryOp)abs_op.sub != UnaryOp::Fabs ||
      abs_op.n_in != 1 || m.in(abs_op, 0) != y_sum)
    return false;

  // Verify `e = (sum - (s - v)) + (term - v)` with `v = s - sum`.
  const OpId e_oi = I.def(m.in(es_op, 1));
  if (!e_oi.valid() || I.region_of(m.in(es_op, 1)) != body_r) return false;
  const Op e_op = m.op(e_oi);
  if (e_op.kind != OpKind::Binary || (BinaryOp)e_op.sub != BinaryOp::Add ||
      e_op.n_in != 2)
    return false;
  auto check_e_order = [&](ValueId lhs, ValueId rhs) -> bool {
    const OpId l_oi = I.def(lhs);
    const OpId r_oi = I.def(rhs);
    if (!l_oi.valid() || !r_oi.valid()) return false;
    const Op l_op = m.op(l_oi);
    const Op r_op = m.op(r_oi);
    if (l_op.kind != OpKind::Binary || (BinaryOp)l_op.sub != BinaryOp::Sub ||
        l_op.n_in != 2 || m.in(l_op, 0) != sum_v)
      return false;
    if (r_op.kind != OpKind::Binary || (BinaryOp)r_op.sub != BinaryOp::Sub ||
        r_op.n_in != 2 || m.in(r_op, 0) != term)
      return false;
    const ValueId v = m.in(r_op, 1);
    const OpId v_oi = I.def(v);
    if (!v_oi.valid()) return false;
    const Op v_op = m.op(v_oi);
    if (v_op.kind != OpKind::Binary || (BinaryOp)v_op.sub != BinaryOp::Sub ||
        v_op.n_in != 2 || m.in(v_op, 0) != y_sum || m.in(v_op, 1) != sum_v)
      return false;
    const OpId sv_oi = I.def(m.in(l_op, 1));
    if (!sv_oi.valid()) return false;
    const Op sv_op = m.op(sv_oi);
    return sv_op.kind == OpKind::Binary &&
           (BinaryOp)sv_op.sub == BinaryOp::Sub && sv_op.n_in == 2 &&
           m.in(sv_op, 0) == y_sum && m.in(sv_op, 1) == v;
  };
  if (!check_e_order(m.in(e_op, 0), m.in(e_op, 1)) &&
      !check_e_order(m.in(e_op, 1), m.in(e_op, 0)))
    return false;

  if (sum_arg) *sum_arg = sum_v;
  if (comp_arg) *comp_arg = comp_v;
  if (term_out) *term_out = term;
  if (y_sum_out) *y_sum_out = y_sum;
  if (y_comp_out) *y_comp_out = y_comp;
  return true;
}
// Collapses pure scalar-carried additive For(lo, hi, {init}) or 2-carried
// Knuth TwoSum For(lo, hi, {init_sum, init_comp}) loops whose per-trip
// increment `term` is loop-invariant (e.g. after data-partitioning a
// value-returning `bernoulli_lpmf(y | p_scalar)` into y==1 / y==0 loops) into
// O(1) `init + N * term` (or TwoSum of `(init_sum, init_comp)` + `N * term`).
int fold_carried_add_invariant_loops(Module& m, uint32_t fn_idx,
                                     PassStats* stats, const FnInfo& I,
                                     LoopDataSliceEvaluator* slice_ev) {
  const RegionId fn_body = m.functions[fn_idx].body;

  struct CarriedPlan {
    OpId loop_oi{};
    RegionId parent_r{};
    bool is_twosum = false;
    ValueId init_sum{};
    ValueId init_comp{};
    ValueId term{};
    ValueId orig_out_sum{};
    ValueId orig_out_comp{};
    int64_t N = 0;
  };
  vector<CarriedPlan> plans;
  std::unordered_set<uint32_t> touched_parents;

  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo = 0, hi = -1;
    if (loop.kind != OpKind::For || (loop.n_out != 1 && loop.n_out != 2) ||
        (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
        loop.n_regions != 1 || !for_bounds(m, I, loop, &lo, &hi) || hi < lo)
      continue;
    const int64_t N = hi - lo + 1;
    // Strictly require N > 0 (and >= 2 to fold a real loop) so `0 * inf`
    // can never be introduced.
    if (N < 2) continue;
    const RegionId body_r = loop.region_id(0);
    const Region& body = m.region(body_r);
    if (body.ops.empty()) continue;

    bool is_twosum = false;
    ValueId term{};
    if (loop.n_out == 1) {
      if (body.args.size() != 2) continue;
      const Op y_op = m.op(body.ops.back());
      if (y_op.kind != OpKind::Yield || y_op.n_in != 1) continue;
      const ValueId acc = body.args[1];
      if (len(m, acc) != 1 || !f64(m, acc) || I.n_uses(acc) != 1) continue;
      const ValueId y_val = m.in(y_op, 0);
      const OpId add_oi = I.def(y_val);
      if (!add_oi.valid() || I.region_of(y_val) != body_r) continue;
      const Op add_op = m.op(add_oi);
      if (add_op.kind != OpKind::Binary ||
          (BinaryOp)add_op.sub != BinaryOp::Add || add_op.n_in != 2 ||
          add_op.law != 0)
        continue;
      if (m.in(add_op, 0) == acc)
        term = m.in(add_op, 1);
      else if (m.in(add_op, 1) == acc)
        term = m.in(add_op, 0);
      else
        continue;
    } else {
      if (!match_twosum_carried_loop(m, I, loop, body_r, nullptr, nullptr,
                                     &term, nullptr, nullptr))
        continue;
      is_twosum = true;
    }

    if (len(m, term) != 1 || !f64(m, term)) continue;
    const RegionId tr = I.region_of(term);
    if (!tr.valid() || I.within(tr, body_r)) continue;
    if (!loop_body_safe_for_target_fold(m, body_r)) continue;
    bool has_ta = false;
    for (OpId oi : body.ops) {
      if (m.op(oi).kind == OpKind::TargetAdd) {
        has_ta = true;
        break;
      }
    }
    if (has_ta) continue;
    if (!provably_bounded_for_scale(m, I, term, (double)N)) continue;
    const RegionId parent_r =
        li.v < I.op_region.size() ? I.op_region[li.v] : RegionId{};
    if (!parent_r.valid()) continue;
    CarriedPlan plan;
    plan.loop_oi = li;
    plan.parent_r = parent_r;
    plan.is_twosum = is_twosum;
    plan.init_sum = m.in(loop, 2);
    plan.term = term;
    plan.orig_out_sum = m.out(loop, 0);
    if (is_twosum) {
      plan.init_comp = m.in(loop, 3);
      plan.orig_out_comp = m.out(loop, 1);
    }
    plan.N = N;
    plans.push_back(plan);
    touched_parents.insert(parent_r.v);
  }
  if (plans.empty()) return 0;
  if (slice_ev) slice_ev->reset();

  std::unordered_map<uint32_t, const CarriedPlan*> by_loop;
  for (const auto& p : plans) by_loop[p.loop_oi.v] = &p;

  Builder b(m);
  for (uint32_t pr_v : touched_parents) {
    const RegionId pr{pr_v};
    const vector<OpId> orig_ops = m.region(pr).ops;
    m.region(pr).ops.clear();
    b.set_region(pr);
    for (OpId oi : orig_ops) {
      auto it = by_loop.find(oi.v);
      if (it == by_loop.end()) {
        m.region(pr).ops.push_back(oi);
        continue;
      }
      const CarriedPlan& p = *it->second;
      const ValueId scaled =
          b.binary(BinaryOp::Mul, b.constant((double)p.N), p.term);
      double init_c = 0.0;
      const bool init_sum_pos_zero = const_scalar(m, I, p.init_sum, &init_c) &&
                                     init_c == 0.0 && !std::signbit(init_c);
      if (p.is_twosum) {
        double comp_c = 0.0;
        const bool init_comp_pos_zero =
            const_scalar(m, I, p.init_comp, &comp_c) && comp_c == 0.0 &&
            !std::signbit(comp_c);
        if (init_sum_pos_zero && init_comp_pos_zero) {
          b.emit(OpKind::Copy, 0, {scaled}, {p.orig_out_sum});
          b.emit(OpKind::Copy, 0, {b.constant(0.0)}, {p.orig_out_comp});
        } else {
          const auto [ns, nc] =
              emit_twosum_step(b, p.init_sum, p.init_comp, scaled);
          b.emit(OpKind::Copy, 0, {ns}, {p.orig_out_sum});
          b.emit(OpKind::Copy, 0, {nc}, {p.orig_out_comp});
        }
      } else {
        ValueId res = scaled;
        if (!init_sum_pos_zero) {
          res = b.binary(BinaryOp::Add, p.init_sum, scaled);
        }
        b.emit(OpKind::Copy, 0, {res}, {p.orig_out_sum});
      }
    }
  }
  if (stats) stats->target_terms_scaled += (int)plans.size();
  (void)fn_body;
  return (int)plans.size();
}

// Collapses pure boolean Or-reduction loops:
//   For(lo, hi, {init}) { (iv, acc) -> Yield(Or(acc, expr(iv))) }
// when `expr(iv)` is a disjunction of conjunctions whose conjuncts are each
// either loop-invariant or pure Stage::Data:
//   OR_{iv} (INV && DATA(iv)) == INV && (OR_{iv} DATA(iv)).
// Evaluates the data-only conjunction across iv = lo..hi at prep time and
// replaces the O(N) loop with an O(1) boolean expression.
int fold_bool_or_reduction_loops(Module& m, const PassOptions& /*opt*/,
                                 PassStats* stats, const FnInfo& I,
                                 const StageMap& stage,
                                 LoopDataSliceEvaluator& slice_ev) {
  static constexpr int64_t kMaxFoldTrips = int64_t{1} << 20;
  static constexpr size_t kMaxTerms = 32;

  PrepEvalBudget& budget = slice_ev.budget();
  if (budget.eval_exhausted()) return 0;

  struct OrPlan {
    OpId loop_oi{};
    RegionId parent_r{};
    ValueId init{};
    ValueId orig_out{};
    bool always_true = false;
    vector<vector<ValueId>> disjuncts;
  };
  vector<OrPlan> plans;
  std::unordered_set<uint32_t> touched_parents;

  {
    for (OpId li : I.ops) {
      if (budget.eval_exhausted()) break;
      const Op loop = m.op(li);
      int64_t lo = 0, hi = -1;
      if (loop.kind != OpKind::For || loop.n_out != 1 || loop.n_in != 3 ||
          loop.n_regions != 1 ||
          (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
          !for_bounds(m, I, loop, &lo, &hi) || hi < lo)
        continue;
      const int64_t N = hi - lo + 1;
      if (N < 1 || N > kMaxFoldTrips) continue;
      const ValueId out = m.out(loop, 0);
      const ValueId init = m.in(loop, 2);
      if (len(m, out) != 1 || m.type(out).elem != Elem::I1 ||
          len(m, init) != 1 || m.type(init).elem != Elem::I1)
        continue;
      const RegionId parent_r = I.op_region[li.v];
      if (!parent_r.valid()) continue;
      const RegionId body_r = loop.region_id(0);
      const Region& body = m.region(body_r);
      if (body.args.size() != 2 || body.ops.empty()) continue;
      const Op y_op = m.op(body.ops.back());
      if (y_op.kind != OpKind::Yield || y_op.n_in != 1) continue;

      const ValueId iv = body.args[0];
      const ValueId acc = body.args[1];
      if (len(m, acc) != 1 || m.type(acc).elem != Elem::I1 ||
          I.n_uses(acc) != 1)
        continue;

      bool body_pure = true;
      for (size_t k = 0; k + 1 < body.ops.size(); ++k) {
        const Op op = m.op(body.ops[k]);
        if (op.n_regions != 0 || !pure_kind(m, op) || op_is_pinned(op) ||
            (op.flags & kMayThrow) != 0) {
          body_pure = false;
          break;
        }
      }
      if (!body_pure) continue;

      const ValueId y_val = m.in(y_op, 0);
      const OpId y_def = I.def(y_val);
      if (!y_def.valid() || I.region_of(y_val) != body_r) continue;
      const Op or_op = m.op(y_def);
      if (or_op.kind != OpKind::Binary || (BinaryOp)or_op.sub != BinaryOp::Or ||
          or_op.n_in != 2)
        continue;
      ValueId term{};
      if (m.in(or_op, 0) == acc)
        term = m.in(or_op, 1);
      else if (m.in(or_op, 1) == acc)
        term = m.in(or_op, 0);
      else
        continue;

      const auto is_loop_inv = [&](ValueId v) -> bool {
        const RegionId r = I.region_of(v);
        return r.valid() && !I.within(r, body_r);
      };

      // Flatten `term` over BinaryOp::Or inside body_r.
      vector<ValueId> disjuncts;
      vector<ValueId> stack = {term};
      bool ok = true;
      while (!stack.empty()) {
        const ValueId v = stack.back();
        stack.pop_back();
        if (disjuncts.size() + stack.size() > kMaxTerms) {
          ok = false;
          break;
        }
        const OpId d = I.def(v);
        if (d.valid() && I.region_of(v) == body_r) {
          const Op dop = m.op(d);
          if (dop.kind == OpKind::Binary && (BinaryOp)dop.sub == BinaryOp::Or &&
              dop.n_in == 2) {
            stack.push_back(m.in(dop, 1));
            stack.push_back(m.in(dop, 0));
            continue;
          }
        }
        disjuncts.push_back(v);
      }
      if (!ok || disjuncts.empty()) continue;

      OrPlan plan;
      plan.loop_oi = li;
      plan.parent_r = parent_r;
      plan.init = init;
      plan.orig_out = out;

      for (ValueId disj : disjuncts) {
        // Flatten each disjunct over BinaryOp::And inside body_r.
        vector<ValueId> inv_cs;
        vector<ValueId> data_cs;
        vector<ValueId> cstack = {disj};
        while (!cstack.empty()) {
          const ValueId v = cstack.back();
          cstack.pop_back();
          if (inv_cs.size() + data_cs.size() + cstack.size() > kMaxTerms) {
            ok = false;
            break;
          }
          const OpId d = I.def(v);
          if (d.valid() && I.region_of(v) == body_r) {
            const Op dop = m.op(d);
            if (dop.kind == OpKind::Binary &&
                (BinaryOp)dop.sub == BinaryOp::And && dop.n_in == 2) {
              cstack.push_back(m.in(dop, 1));
              cstack.push_back(m.in(dop, 0));
              continue;
            }
          }
          if (len(m, v) != 1 || m.type(v).elem != Elem::I1) {
            ok = false;
            break;
          }
          if (is_loop_inv(v)) {
            inv_cs.push_back(v);
          } else if (stage.of(v).kind != Stage::Gradient) {
            data_cs.push_back(v);
          } else {
            ok = false;
            break;
          }
        }
        if (!ok) break;
        if (!data_cs.empty()) {
          bool any_true = false;
          if (!slice_ev.eval_any_conjunction(data_cs, body_r, iv, lo, N,
                                             &any_true)) {
            ok = false;
            break;
          }
          if (!any_true) continue;
        }
        if (inv_cs.empty()) {
          plan.always_true = true;
          break;
        }
        plan.disjuncts.push_back(std::move(inv_cs));
      }
      if (!ok) continue;
      plans.push_back(std::move(plan));
      touched_parents.insert(parent_r.v);
    }
  }

  if (plans.empty()) return 0;
  slice_ev.reset();

  std::unordered_map<uint32_t, const OrPlan*> by_loop;
  for (const auto& p : plans) by_loop[p.loop_oi.v] = &p;

  Builder b(m);
  auto const_i1 = [&](bool v) -> ValueId {
    const uint32_t at = (uint32_t)m.pool.size();
    m.pool.push_back(v ? 1.0 : 0.0);
    Type t = Type::scalar(Elem::I1);
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, at);
  };

  auto is_canonical_i1 = [&](ValueId v) -> bool {
    const OpId vd = I.def(v);
    if (!vd.valid()) return false;
    const Op vop = m.op(vd);
    if (vop.kind == OpKind::Cmp) return true;
    if (vop.kind == OpKind::Unary && (UnaryOp)vop.sub == UnaryOp::Not)
      return true;
    if (vop.kind == OpKind::Binary && ((BinaryOp)vop.sub == BinaryOp::And ||
                                       (BinaryOp)vop.sub == BinaryOp::Or))
      return true;
    double cv = 0.0;
    return const_scalar(m, I, v, &cv) && !std::signbit(cv) &&
           (cv == 0.0 || cv == 1.0);
  };

  for (uint32_t pr_v : touched_parents) {
    const RegionId pr{pr_v};
    const vector<OpId> orig_ops = m.region(pr).ops;
    m.region(pr).ops.clear();
    b.set_region(pr);
    for (OpId oi : orig_ops) {
      auto it = by_loop.find(oi.v);
      if (it == by_loop.end()) {
        m.region(pr).ops.push_back(oi);
        continue;
      }
      const OrPlan& p = *it->second;
      if (p.always_true) {
        b.emit(OpKind::Copy, 0, {const_i1(true)}, {p.orig_out});
        continue;
      }
      double ic = 1.0;
      const bool init_false = const_scalar(m, I, p.init, &ic) && ic == 0.0;
      ValueId res{};
      if (!init_false) res = p.init;
      for (const auto& inv_cs : p.disjuncts) {
        ValueId conj = inv_cs[0];
        for (size_t k = 1; k < inv_cs.size(); ++k)
          conj = b.binary(BinaryOp::And, conj, inv_cs[k]);
        res = res.valid() ? b.binary(BinaryOp::Or, res, conj) : conj;
      }
      if (!res.valid()) {
        res = init_false ? const_i1(false) : p.init;
      }
      if (!is_canonical_i1(res)) {
        res = b.binary(BinaryOp::Or, const_i1(false), res);
      }
      b.emit(OpKind::Copy, 0, {res}, {p.orig_out});
    }
  }
  if (stats) stats->target_terms_scaled += (int)plans.size();
  return (int)plans.size();
}
}  // namespace pass_detail

int pass_fold_loop_target_terms(Module& m, uint32_t fn_idx,
                                const PassOptions& opt, PassStats* stats,
                                int64_t* total_eval_ops) {
  PrepEvalBudget budget;
  if (total_eval_ops) budget.eval_ops = *total_eval_ops;
  StagedLoopEvalOptions sopt;
  sopt.fold_target_terms = true;
  sopt.fold_carried_add_inv = true;
  sopt.fold_bool_or = true;
  const StagedLoopEvalResult res =
      run_staged_loop_partial_eval(m, fn_idx, opt, sopt, &budget, stats);
  if (total_eval_ops) *total_eval_ops = budget.eval_ops;
  return res.target_fold_rewrites;
}

int pass_guard_inv_target_loops(Module& m, uint32_t fn_idx, PassStats* stats) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;
  static constexpr int64_t kMaxFoldTrips = int64_t{1} << 20;

  const FnInfo I = analyze(m, fn_idx);
  const RegionId fn_body = m.functions[fn_idx].body;

  // Map region -> owning If condition (to avoid re-guarding an already-guarded
  // loop).
  std::unordered_map<uint32_t, ValueId> else_arm_cond;
  walk_regions(m, fn_body, [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::If && op.n_in == 1 && op.n_regions == 2)
        else_arm_cond[op.region_id(1).v] = m.in(op, 0);
    }
  });

  // Map region -> enclosing loop op so we preserve kCompensated on the fast
  // path whenever mark_target_folds would have compensated the original loop
  // (total terms across this loop and enclosing loops >= kFoldMinTerms or
  // dynamic).
  std::vector<OpId> loop_of(m.regions.size(), OpId{});
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (is_loop(op.kind)) {
      for (int k = 0; k < op.n_regions; ++k) loop_of[op.region_id(k).v] = oi;
    }
  }

  struct GuardPlan {
    OpId loop_oi{};
    RegionId parent_r{};
    ValueId lo_val{};
    ValueId hi_val{};
    int64_t N = 0;
    uint8_t ta_flags = kEffect;
    uint8_t fast_ta_flags = kEffect;
    ValueId term{};
    vector<OpId> inv_ops;
  };
  vector<GuardPlan> plans;
  std::unordered_set<uint32_t> touched_parents;

  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo = 0, hi = -1;
    if (loop.kind != OpKind::For || loop.n_out != 0 || loop.n_in != 2 ||
        loop.n_regions != 1 ||
        (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
        !for_bounds(m, I, loop, &lo, &hi))
      continue;
    const int64_t N = hi - lo + 1;
    if (N < 2 || N > kMaxFoldTrips) continue;
    const RegionId parent_r = I.op_region[li.v];
    if (!parent_r.valid()) continue;
    const RegionId body_r = loop.region_id(0);
    const Region& body = m.region(body_r);
    if (body.args.size() != 1 || body.ops.empty()) continue;
    if (m.op(body.ops.back()).kind != OpKind::Yield ||
        m.op(body.ops.back()).n_in != 0)
      continue;

    const ValueId iv = body.args[0];
    std::unordered_set<uint32_t> uses_iv;
    uses_iv.insert(iv.v);

    int n_ta = 0;
    OpId ta_oi{};
    vector<OpId> inv_ops;
    bool ok = true;
    for (size_t k = 0; k + 1 < body.ops.size(); ++k) {
      const OpId oi = body.ops[k];
      const Op op = m.op(oi);
      if (op.kind == OpKind::TargetAdd) {
        if (++n_ta > 1 || op.n_in != 1 || len(m, m.in(op, 0)) != 1 ||
            !f64(m, m.in(op, 0)) || uses_iv.count(m.in(op, 0).v)) {
          ok = false;
          break;
        }
        ta_oi = oi;
        continue;
      }
      if (op.n_regions != 0 || !pure_kind(m, op) || op_is_pinned(op) ||
          (op.flags & kMayThrow) != 0) {
        ok = false;
        break;
      }
      for (int j = 0; j < op.n_in; ++j) {
        if (uses_iv.count(m.in(op, j).v)) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      inv_ops.push_back(oi);
    }
    if (!ok || n_ta != 1) continue;

    const Op ta_op = m.op(ta_oi);
    const ValueId term = m.in(ta_op, 0);
    // Skip if already the cold else-arm fallback of `If (|term| <= bound)`.
    if (auto it = else_arm_cond.find(parent_r.v); it != else_arm_cond.end()) {
      const OpId cd = I.def(it->second);
      if (cd.valid()) {
        const Op cop = m.op(cd);
        if (cop.kind == OpKind::Cmp && (CmpOp)cop.sub == CmpOp::Le &&
            cop.n_in == 2) {
          const OpId fd = I.def(m.in(cop, 0));
          if (fd.valid() && m.op(fd).kind == OpKind::Unary &&
              (UnaryOp)m.op(fd).sub == UnaryOp::Fabs && m.op(fd).n_in == 1 &&
              m.in(m.op(fd), 0) == term)
            continue;
        }
      }
    }
    int64_t total_terms = N;
    for (RegionId r = parent_r; r.valid() && total_terms >= 0;
         r = I.region_parent[r.v]) {
      const OpId enc = loop_of[r.v];
      if (!enc.valid()) continue;
      int64_t elo = 0, ehi = -1;
      if (m.op(enc).kind == OpKind::For &&
          for_bounds(m, I, m.op(enc), &elo, &ehi) && ehi >= elo) {
        const int64_t t = ehi - elo + 1;
        total_terms = (t > INT32_MAX / std::max<int64_t>(1, total_terms))
                          ? INT32_MAX
                          : total_terms * t;
      } else {
        total_terms = -1;
      }
    }
    GuardPlan plan;
    plan.loop_oi = li;
    plan.parent_r = parent_r;
    plan.lo_val = m.in(loop, 0);
    plan.hi_val = m.in(loop, 1);
    plan.N = N;
    plan.ta_flags = ta_op.flags;
    plan.fast_ta_flags =
        (uint8_t)(ta_op.flags |
                  ((total_terms < 0 || total_terms >= kFoldMinTerms)
                       ? kCompensated
                       : 0));
    plan.term = term;
    plan.inv_ops = std::move(inv_ops);
    plans.push_back(std::move(plan));
    touched_parents.insert(parent_r.v);
  }

  if (plans.empty()) return 0;

  std::unordered_map<uint32_t, const GuardPlan*> by_loop;
  for (const auto& p : plans) by_loop[p.loop_oi.v] = &p;

  Builder b(m);
  for (uint32_t pr_v : touched_parents) {
    const RegionId pr{pr_v};
    const vector<OpId> orig_ops = m.region(pr).ops;
    m.region(pr).ops.clear();
    b.set_region(pr);
    for (OpId oi : orig_ops) {
      auto it = by_loop.find(oi.v);
      if (it == by_loop.end()) {
        m.region(pr).ops.push_back(oi);
        continue;
      }
      const GuardPlan& p = *it->second;
      for (OpId inv_oi : p.inv_ops) m.region(pr).ops.push_back(inv_oi);
      const double safe_bound = kMaxSafeScaledAbs / (double)p.N;
      const ValueId abs_t = b.unary(UnaryOp::Fabs, p.term);
      const ValueId is_safe = b.cmp(CmpOp::Le, abs_t, b.constant(safe_bound));
      b.if_else(
          is_safe,
          [&]() -> std::vector<ValueId> {
            const ValueId scaled =
                b.binary(BinaryOp::Mul, b.constant((double)p.N), p.term);
            b.emit(OpKind::TargetAdd, 0, {scaled}, {}, 0, 0, p.fast_ta_flags);
            return {};
          },
          [&]() -> std::vector<ValueId> {
            b.for_loop(p.lo_val, p.hi_val, {},
                       [&](ValueId, const std::vector<ValueId>&) {
                         b.emit(OpKind::TargetAdd, 0, {p.term}, {}, 0, 0,
                                p.ta_flags);
                         return std::vector<ValueId>{};
                       });
            return {};
          });
    }
  }
  if (stats) stats->target_terms_scaled += (int)plans.size();
  return (int)plans.size();
}

int pass_sink_target_add_twosum(Module& m, uint32_t fn_idx) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role != FunctionRole::LogProb) return 0;
  // Sink TargetAdd of scalar addition / 1-output If trees whose leaves are
  // compensated TwoSum For-reduction loops (the shape of stdlib densities
  // called inside user-defined *_lpdf wrappers) directly into TargetAdd
  // inside those loops, enabling kForBlock + kForChunkReduce + FwdBwd fusion.
  const auto is_twosum_for = [&](const FnInfo& I, OpId oi,
                                 ReduceLoopShape* out_shape, int* sum_k,
                                 int* comp_k) -> bool {
    const Op op = m.op(oi);
    if (op.kind != OpKind::For || op.n_out != 2 || op.n_regions != 1 ||
        (op.law & (kForReverse | kLoopPushTrip)) != 0 || op.n_in < 4)
      return false;
    ReduceLoopShape shape;
    if (!match_reduce_loop(m, oi, &shape, &I.def_op)) return false;
    if (shape.carries.size() != 2) return false;
    int sk = -1, ck = -1;
    for (int k = 0; k < 2; ++k) {
      if (shape.carries[(size_t)k].kind == ReduceCarry::kTwoSumSum) sk = k;
      if (shape.carries[(size_t)k].kind == ReduceCarry::kTwoSumComp) ck = k;
    }
    if (sk < 0 || ck < 0 ||
        shape.carries[(size_t)sk].term != shape.carries[(size_t)ck].term)
      return false;
    const ValueId term = shape.carries[(size_t)sk].term;
    if (len(m, term) != 1 || !f64(m, term)) return false;
    for (int k = 0; k < 2; ++k) {
      const ValueId init = m.in(op, 2 + k);
      const OpId id = I.def(init);
      if (!id.valid() || m.op(id).kind != OpKind::Const) return false;
      const double v = m.pool[m.op(id).aux];
      if (v != 0.0 || std::signbit(v)) return false;
    }
    bool pure_body = true;
    walk_region(m, op.region_id(0), [&](OpId boi, RegionId) {
      const Op bo = m.op(boi);
      if (bo.kind == OpKind::TargetAdd || bo.kind == OpKind::Reject ||
          bo.kind == OpKind::FatalError || bo.kind == OpKind::Print ||
          bo.kind == OpKind::Rng || bo.kind == OpKind::CallKernel)
        pure_body = false;
    });
    if (!pure_body) return false;
    if (out_shape) *out_shape = std::move(shape);
    if (sum_k) *sum_k = sk;
    if (comp_k) *comp_k = ck;
    return true;
  };
  const auto is_twosum_add = [&](const FnInfo& I, OpId add_oi, RegionId r,
                                 OpId* loop_oi_out,
                                 ReduceLoopShape* shape_out) -> bool {
    const Op op = m.op(add_oi);
    if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Add ||
        op.n_in != 2 || op.n_out != 1)
      return false;
    const ValueId a = m.in(op, 0), b = m.in(op, 1);
    if (a == b || I.n_uses(a) != 1 || I.n_uses(b) != 1) return false;
    const OpId da = I.def(a), db = I.def(b);
    if (!da.valid() || da != db || I.op_region[da.v] != r) return false;
    ReduceLoopShape sh;
    int sk = -1, ck = -1;
    if (!is_twosum_for(I, da, &sh, &sk, &ck)) return false;
    const ValueId s = m.out(m.op(da), sk), c = m.out(m.op(da), ck);
    if (!((a == s && b == c) || (a == c && b == s))) return false;
    if (loop_oi_out) *loop_oi_out = da;
    if (shape_out) *shape_out = std::move(sh);
    return true;
  };
  const auto no_barrier = [&](RegionId r, size_t lo_p, size_t hi_p) -> bool {
    const auto& rops = m.region(r).ops;
    for (size_t p = lo_p + 1; p < hi_p; ++p) {
      bool bad = false;
      const auto chk = [&](OpId xoi) {
        const Op x = m.op(xoi);
        if (x.kind == OpKind::TargetAdd || x.kind == OpKind::FatalError ||
            x.kind == OpKind::Print || x.kind == OpKind::Rng)
          bad = true;
      };
      chk(rops[p]);
      const Op op = m.op(rops[p]);
      for (int k = 0; !bad && k < op.n_regions; ++k)
        walk_region(m, op.region_id(k), [&](OpId xoi, RegionId) { chk(xoi); });
      if (bad) return false;
    }
    return true;
  };
  const std::function<bool(const FnInfo&, ValueId, RegionId, int)>
      leads_to_twosum =
          [&](const FnInfo& I, ValueId v, RegionId r, int depth) -> bool {
    if (depth > 12 || len(m, v) != 1 || !f64(m, v) || I.n_uses(v) != 1)
      return false;
    const OpId d = I.def(v);
    if (!d.valid() || I.op_region[d.v] != r) return false;
    const Op op = m.op(d);
    if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
        op.n_in == 2 && op.n_out == 1) {
      if (is_twosum_add(I, d, r, nullptr, nullptr)) return true;
      return leads_to_twosum(I, m.in(op, 0), r, depth + 1) ||
             leads_to_twosum(I, m.in(op, 1), r, depth + 1);
    }
    if (op.kind == OpKind::If && op.n_out == 1 && op.n_regions == 2) {
      for (int b = 0; b < 2; ++b) {
        const RegionId br = op.region_id(b);
        const auto& bops = m.region(br).ops;
        if (bops.empty() || m.op(bops.back()).kind != OpKind::Yield ||
            m.op(bops.back()).n_in != 1)
          return false;
      }
      for (int b = 0; b < 2; ++b) {
        const RegionId br = op.region_id(b);
        const ValueId yv = m.in(m.op(m.region(br).ops.back()), 0);
        if (leads_to_twosum(I, yv, br, depth + 1)) return true;
      }
    }
    return false;
  };

  // Moving the wrapper's terms into the live target changes where the sums
  // round, and so where they can overflow: with a target of 1e308, a
  // wrapper `normal_lpdf(...) + a + b` at a = 1e308, b = -1e308 returns a
  // finite value, but adding a and b to the target one at a time gives
  // +Inf. The rewrite keeps the nonfinite class of the result only when
  // every value that it moves is bounded, whenever it is finite, by
  // kMaxSafeScaledAbs (derive_facts kMaxAbs). Adding such a value to a
  // finite double cannot overflow (it is far below half an ulp of DBL_MAX),
  // and up to 2^53 of them sum to less than 1e116. Then no partial sum
  // overflows in either order, and both results are nonfinite exactly when
  // the target or one of the values already is, with the same class.
  const auto bounded = [&](const FnInfo& I, ValueId v) {
    return derive_facts(m, I, v, kMaxAbs).max_abs <= kMaxSafeScaledAbs;
  };
  // Whether the tree of v, which Rules 1 and 3 would take apart, has only
  // bounded leaves: the term of each TwoSum loop and every other addend.
  // An If node that is the whole operand of the TargetAdd (depth 0) moves
  // the TargetAdd into its branches unchanged (Rule 2), where the TargetAdd
  // of each branch is checked again. An If node below an addition is
  // different: Rule 1 gives it a TargetAdd of its own, so its result is
  // added to the target before the other addends. Then the yielded value of
  // each arm must pass this check too. Otherwise `TargetAdd(if1 + if2)`,
  // where the arms that are taken yield +1e308 and -1e308, would add +1e308
  // to a target of 1e308 first and give +Inf. `has_loop` says whether the
  // tree reaches a TwoSum loop.
  const std::function<bool(const FnInfo&, ValueId, RegionId, int, bool*)>
      safe_to_split = [&](const FnInfo& I, ValueId v, RegionId r, int depth,
                          bool* has_loop) -> bool {
    if (depth > 12) return false;
    const OpId d = I.def(v);
    if (d.valid() && I.op_region[d.v] == r && I.n_uses(v) == 1 &&
        len(m, v) == 1 && f64(m, v)) {
      const Op op = m.op(d);
      if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
          op.n_in == 2 && op.n_out == 1) {
        OpId loop_oi;
        ReduceLoopShape sh;
        if (is_twosum_add(I, d, r, &loop_oi, &sh)) {
          *has_loop = true;
          return bounded(I, sh.carries[0].term);
        }
        return safe_to_split(I, m.in(op, 0), r, depth + 1, has_loop) &&
               safe_to_split(I, m.in(op, 1), r, depth + 1, has_loop);
      }
      if (op.kind == OpKind::If && leads_to_twosum(I, v, r, depth)) {
        // leads_to_twosum checked that each arm ends in a one-value Yield.
        *has_loop = true;
        if (depth == 0) return true;
        for (int b = 0; b < 2; ++b) {
          const RegionId br = op.region_id(b);
          const ValueId yv = m.in(m.op(m.region(br).ops.back()), 0);
          if (!safe_to_split(I, yv, br, depth + 1, has_loop)) return false;
        }
        return true;
      }
    }
    return bounded(I, v);
  };

  int sunk = 0;
  for (int iter = 0; iter < 64; ++iter) {
    const FnInfo I = analyze(m, fn_idx);
    bool changed = false;
    vector<RegionId> regs;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regs.push_back(r); });
    for (RegionId r : regs) {
      if (changed) break;
      const auto rops = m.region(r).ops;
      std::unordered_map<uint32_t, size_t> pos;
      for (size_t p = 0; p < rops.size(); ++p) pos[rops[p].v] = p;
      for (size_t p = 0; p < rops.size() && !changed; ++p) {
        const Op ta = m.op(rops[p]);
        if (ta.kind != OpKind::TargetAdd || ta.n_in != 1) continue;
        const ValueId v = m.in(ta, 0);
        if (!leads_to_twosum(I, v, r, 0)) continue;
        bool has_loop = false;
        if (!safe_to_split(I, v, r, 0, &has_loop) || !has_loop) continue;
        const OpId d = I.def(v);
        const size_t dp = pos.at(d.v);
        if (!no_barrier(r, dp, p)) continue;
        const uint8_t ta_flags = (uint8_t)(ta.flags | kCompensated | kEffect);
        const Op dop = m.op(d);
        // Rule 3: TargetAdd(s + c) where (s, c) is a TwoSum For loop.
        OpId loop_oi;
        ReduceLoopShape sh;
        if (is_twosum_add(I, d, r, &loop_oi, &sh)) {
          const size_t lp = pos.at(loop_oi.v);
          if (!no_barrier(r, lp, p)) continue;
          const Op lop = m.op(loop_oi);
          const RegionId old_br = lop.region_id(0);
          const ValueId lo = m.in(lop, 0), hi = m.in(lop, 1);
          const ValueId iv = m.region(old_br).args[0];
          const ValueId term = sh.carries[0].term;
          std::unordered_set<uint32_t> red_set;
          for (OpId roi : sh.reduction_ops) red_set.insert(roi.v);
          const RegionId new_br{(uint32_t)m.regions.size()};
          m.regions.emplace_back();
          m.region(new_br).args = {iv};
          for (OpId boi : m.region(old_br).ops) {
            if (red_set.count(boi.v) || m.op(boi).kind == OpKind::Yield)
              continue;
            m.region(new_br).ops.push_back(boi);
          }
          m.region(new_br).ops.push_back(
              add_op(m, OpKind::TargetAdd, 0, {term}, {}, 0, 0, ta_flags));
          m.region(new_br).ops.push_back(add_op(m, OpKind::Yield, 0, {}, {}));
          Op fl = lop;
          fl.n_in = 2;
          fl.first_in = (uint32_t)m.operands.size();
          m.operands.push_back(lo);
          m.operands.push_back(hi);
          fl.n_out = 0;
          fl.first_out = (uint32_t)m.operands.size();
          fl.law = (uint8_t)(lop.law | kForBlock);
          fl.n_regions = 1;
          fl.first_region = new_br.v;
          const OpId new_loop = m.add_op(fl);
          vector<OpId> out;
          out.reserve(rops.size());
          for (size_t q = 0; q < rops.size(); ++q) {
            if (q == lp)
              out.push_back(new_loop);
            else if (q == dp || q == p)
              continue;
            else
              out.push_back(rops[q]);
          }
          m.region(r).ops = std::move(out);
          changed = true;
          ++sunk;
          break;
        }
        // Rule 2: TargetAdd(If(cond) { Yield(a) } else { Yield(b) }).
        if (dop.kind == OpKind::If && dop.n_out == 1 && dop.n_regions == 2) {
          for (int b = 0; b < 2; ++b) {
            const RegionId br = dop.region_id(b);
            auto& bops = m.region(br).ops;
            const ValueId yv = m.in(m.op(bops.back()), 0);
            bops.pop_back();
            bops.push_back(
                add_op(m, OpKind::TargetAdd, 0, {yv}, {}, 0, 0, ta_flags));
            bops.push_back(add_op(m, OpKind::Yield, 0, {}, {}));
          }
          Op ni = dop;
          ni.n_out = 0;
          ni.first_out = (uint32_t)m.operands.size();
          const OpId new_if = m.add_op(ni);
          vector<OpId> out;
          out.reserve(rops.size());
          for (size_t q = 0; q < rops.size(); ++q) {
            if (q == dp)
              out.push_back(new_if);
            else if (q == p)
              continue;
            else
              out.push_back(rops[q]);
          }
          m.region(r).ops = std::move(out);
          changed = true;
          ++sunk;
          break;
        }
        // Rule 1: TargetAdd(a + b) -> TargetAdd(a); TargetAdd(b).
        if (dop.kind == OpKind::Binary && (BinaryOp)dop.sub == BinaryOp::Add) {
          const ValueId a = m.in(dop, 0), b = m.in(dop, 1);
          const bool la = leads_to_twosum(I, a, r, 0);
          const bool lb = leads_to_twosum(I, b, r, 0);
          ValueId first = a, second = b;
          if (!la && lb) {
            first = b;
            second = a;
          } else if (la && lb) {
            const size_t pa = pos.at(I.def(a).v), pb = pos.at(I.def(b).v);
            if (pb < pa) {
              first = b;
              second = a;
            }
          }
          const OpId ta1 =
              add_op(m, OpKind::TargetAdd, 0, {first}, {}, 0, 0, ta_flags);
          const OpId ta2 =
              add_op(m, OpKind::TargetAdd, 0, {second}, {}, 0, 0, ta_flags);
          vector<OpId> out;
          out.reserve(rops.size() + 1);
          for (size_t q = 0; q < rops.size(); ++q) {
            if (q == dp) continue;
            if (q == p) {
              out.push_back(ta1);
              out.push_back(ta2);
            } else {
              out.push_back(rops[q]);
            }
          }
          m.region(r).ops = std::move(out);
          changed = true;
          ++sunk;
          break;
        }
      }
    }
    if (!changed) break;
  }
  if (sunk > 0) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "sink_target_add_twosum");
  }
  return sunk;
}
namespace pass_detail {
bool is_hoistable_unary_kernel(const KernelSite& s, int64_t u_len) {
  if (s.stateful || s.make_state != nullptr || s.dyn_lengths != 0 ||
      s.may_throw || !s.idata.empty() || s.udata != nullptr || s.n_in != 1 ||
      s.in_len[0] != s.out_len)
    return false;
  switch (s.opcode) {
    case OP_EXPV:
    case OP_LOGV:
    case OP_TANHV:
    case OP_SQRT:
    case OP_SQUARE:
    case OP_NEG:
      return s.variant == 0;
    case OP_INV_LOGIT:
    case OP_LOGIT:
      return s.variant == kUnaryScalarExact || (s.variant == 0 && u_len > 1);
    default:
      return s.variant == 0 && is_table_unary(s.opcode);
  }
}
}  // namespace pass_detail
namespace {
// Upper bound on max_i |adj(v)[i]| proven structurally from forward uses of v,
// or +inf when unknown/unbounded. Used to ensure hoisting a
// unary op past Gather cannot overflow scatter_sum(seed) before multiplying by
// the unary derivative (e.g. sum(1e308 * (log(gather(x, idx)) - log(1e308)))).
// Note: we intentionally allow regrouping sum_i(seed_i * f'(x[j])) into
// (sum_i seed_i) * f'(x[j]) for unbounded-derivative unary ops (such as log,
// sqrt, exp, asin). On singular boundary inputs where f'(x[j]) = +-inf and some
// lane seed_i == 0 while sum_i seed_i != 0, hoisting yields +-inf (the true
// one-sided derivative limit) instead of IEEE 0 * inf = NaN; both non-finite
// gradients reject identically during HMC/NUTS sampling.
double max_seed_bound(const Module& m, uint32_t fn_idx, const FnInfo& I,
                      ValueId root) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr int kMaxDepth = 32;
  const Function& fn = m.functions.at(fn_idx);
  std::unordered_map<uint32_t, double> memo;

  auto is_result = [&](ValueId v) -> bool {
    for (ValueId r : fn.results)
      if (r == v) return true;
    return false;
  };

  auto const_max_abs = [&](ValueId v) -> double {
    if (m.type(v).size_class != SizeClass::Static) return kInf;
    const double* p = const_data(m, I, v);
    if (!p) return kInf;
    const int64_t n = len(m, v);
    double mx = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      if (!std::isfinite(p[i])) return kInf;
      mx = std::max(mx, std::fabs(p[i]));
    }
    return mx;
  };

  auto const_max_inv = [&](ValueId v) -> double {
    if (m.type(v).size_class != SizeClass::Static) return kInf;
    const double* p = const_data(m, I, v);
    if (!p) return kInf;
    const int64_t n = len(m, v);
    double mx = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double inv = std::fabs(1.0 / p[i]);
      if (!std::isfinite(inv)) return kInf;
      mx = std::max(mx, inv);
    }
    return mx;
  };

  // Returns true if region `use_r` is inside `def_r` without crossing any loop
  // (For/While) boundary, so each use executes at most once per evaluation of
  // v.
  auto single_trip_nested = [&](RegionId use_r, RegionId def_r) -> bool {
    RegionId r = use_r;
    for (int guard = 0; r.valid() && guard < 1 << 16; ++guard) {
      if (r == def_r) return true;
      const OpId owner = I.region_owner[r.v];
      if (!owner.valid() || m.op(owner).kind != OpKind::If) return false;
      r = I.region_parent[r.v];
    }
    return false;
  };

  std::function<double(ValueId, int)> bound_of = [&](ValueId v,
                                                     int depth) -> double {
    if (depth > kMaxDepth || is_result(v)) return kInf;
    const auto it = memo.find(v.v);
    if (it != memo.end()) return it->second < 0.0 ? kInf : it->second;
    memo[v.v] = -1.0;

    const RegionId def_r = I.region_of(v);
    const bool v_static = m.type(v).size_class == SizeClass::Static;
    const int64_t lv = v_static ? len(m, v) : -1;
    double total = 0.0;

    for (const auto& u : I.users[v.v]) {
      const OpId u_oi = u.first;
      const Op uop = m.op(u_oi);
      const int k = u.second;
      if (!single_trip_nested(I.op_region[u_oi.v], def_r)) {
        total = kInf;
        break;
      }

      double contrib = kInf;
      switch (uop.kind) {
        case OpKind::TargetAdd:
          contrib = 1.0;
          break;
        case OpKind::Cmp:
        case OpKind::CheckIndex:
        case OpKind::Print:
        case OpKind::Reject:
        case OpKind::FatalError:
          contrib = 0.0;
          break;
        case OpKind::Copy:
        case OpKind::Reshape:
        case OpKind::Concat:
          contrib = bound_of(m.out(uop, 0), depth + 1);
          break;
        case OpKind::Broadcast: {
          const ValueId out = m.out(uop, 0);
          if (m.type(out).size_class == SizeClass::Static) {
            contrib = (double)len(m, out) * bound_of(out, depth + 1);
          }
          break;
        }
        case OpKind::Extract:
          contrib = (k == 0) ? bound_of(m.out(uop, 0), depth + 1) : 0.0;
          break;
        case OpKind::Insert:
          // Insert operands are (base, idx..., val): only base (0) and the
          // inserted value (n_in - 1) receive adjoints; index operands do not.
          contrib = (k == 0 || k + 1 == uop.n_in)
                        ? bound_of(m.out(uop, 0), depth + 1)
                        : 0.0;
          break;
        case OpKind::Gather: {
          if (k != 0) {
            contrib = 0.0;
          } else {
            const ValueId out = m.out(uop, 0);
            if (m.type(out).size_class == SizeClass::Static) {
              contrib = (double)len(m, out) * bound_of(out, depth + 1);
            }
          }
          break;
        }
        case OpKind::Select:
          contrib = (k == 0) ? 0.0 : bound_of(m.out(uop, 0), depth + 1);
          break;
        case OpKind::Unary: {
          const ValueId out = m.out(uop, 0);
          // An invalid opcode (Count_ or past it) falls through to +Inf.
          if (uop.sub < static_cast<uint32_t>(UnaryOp::Count_) &&
              !unary_has_pullback((UnaryOp)uop.sub)) {
            contrib = 0.0;  // no adjoint reaches the operand
            break;
          }
          switch ((UnaryOp)uop.sub) {
            case UnaryOp::Neg:
            case UnaryOp::Fabs:
            case UnaryOp::Tanh:
            case UnaryOp::Sin:
            case UnaryOp::Cos:
            case UnaryOp::Atan:
            case UnaryOp::InvLogit:
              contrib = bound_of(out, depth + 1);
              break;
            default:
              contrib = kInf;
              break;
          }
          break;
        }
        case OpKind::Binary: {
          const ValueId out = m.out(uop, 0);
          double bcast = 1.0;
          if (v_static && lv == 1 &&
              m.type(out).size_class == SizeClass::Static && len(m, out) > 1) {
            bcast = (double)len(m, out);
          } else if (!v_static || m.type(out).size_class != SizeClass::Static) {
            break;
          }
          switch ((BinaryOp)uop.sub) {
            case BinaryOp::Add:
            case BinaryOp::Sub:
            case BinaryOp::LogSumExp:
            case BinaryOp::Fmax:
            case BinaryOp::Fmin:
              contrib = bcast * bound_of(out, depth + 1);
              break;
            case BinaryOp::Mul: {
              const double scale = const_max_abs(m.in(uop, 1 - k));
              if (std::isfinite(scale))
                contrib = bcast * scale * bound_of(out, depth + 1);
              break;
            }
            case BinaryOp::Div: {
              if (k == 0) {
                const double scale = const_max_inv(m.in(uop, 1));
                if (std::isfinite(scale))
                  contrib = bcast * scale * bound_of(out, depth + 1);
              }
              break;
            }
            default:
              contrib = kInf;
              break;
          }
          break;
        }
        case OpKind::Ternary: {
          const ValueId out = m.out(uop, 0);
          if (!v_static || m.type(out).size_class != SizeClass::Static) break;
          const double bcast =
              (lv == 1 && len(m, out) > 1) ? (double)len(m, out) : 1.0;
          if ((TernaryOp)uop.sub == TernaryOp::Fma) {
            if (k == 2) {
              contrib = bcast * bound_of(out, depth + 1);
            } else if (k == 0 || k == 1) {
              const double scale = const_max_abs(m.in(uop, 1 - k));
              if (std::isfinite(scale))
                contrib = bcast * scale * bound_of(out, depth + 1);
            }
          }
          break;
        }
        case OpKind::Reduce: {
          const ValueId out = m.out(uop, 0);
          switch ((ReduceOp)uop.sub) {
            case ReduceOp::Sum:
            case ReduceOp::Max:
            case ReduceOp::Min:
            case ReduceOp::LogSumExp:
              contrib = bound_of(out, depth + 1);
              break;
            default:
              contrib = kInf;
              break;
          }
          break;
        }
        case OpKind::CallKernel: {
          if ((KernelCall)uop.sub != KernelCall::Forward || uop.n_out != 1)
            break;
          const KernelSite& s = m.site(uop.site_id());
          if (k < 6 && ((s.adjoint_mask >> k) & 1u) == 0) {
            contrib = 0.0;
            break;
          }
          if (s.dyn_lengths != 0) break;
          const ValueId out = m.out(uop, 0);
          if (!v_static || m.type(out).size_class != SizeClass::Static) break;
          const double bcast =
              (lv == 1 && len(m, out) > 1) ? (double)len(m, out) : 1.0;
          switch (s.opcode) {
            case OP_SUM_VEC:
            case OP_MEAN:
            case OP_LOG_SUM_EXP:
            case OP_NEG:
              contrib = bound_of(out, depth + 1);
              break;
            case OP_REDUCE_ROWS:
              if (s.variant < (uint8_t)ReduceOp::Count_)
                contrib = bound_of(out, depth + 1);
              break;
            case OP_ADD:
            case OP_ADD_N:
            case OP_SUB:
            case OP_LSE2:
              contrib = bcast * bound_of(out, depth + 1);
              break;
            case OP_MUL:
              if (uop.n_in == 2) {
                const double scale = const_max_abs(m.in(uop, 1 - k));
                if (std::isfinite(scale))
                  contrib = bcast * scale * bound_of(out, depth + 1);
              }
              break;
            case OP_GATHER:
              if (k == 0)
                contrib = (double)len(m, out) * bound_of(out, depth + 1);
              break;
            default:
              contrib = kInf;
              break;
          }
          break;
        }
        case OpKind::Yield: {
          const RegionId yr = I.op_region[u_oi.v];
          const OpId owner = I.region_owner[yr.v];
          if (owner.valid() && m.op(owner).kind == OpKind::If &&
              k < m.op(owner).n_out) {
            contrib = bound_of(m.out(m.op(owner), k), depth + 1);
          }
          break;
        }
        default:
          contrib = kInf;
          break;
      }

      if (!std::isfinite(contrib)) {
        total = kInf;
        break;
      }
      total += contrib;
      if (!std::isfinite(total)) {
        total = kInf;
        break;
      }
    }

    memo[v.v] = total;
    return total;
  };

  return bound_of(root, 0);
}
}  // namespace

int pass_hoist_unary_past_gather(Module& m, uint32_t fn_idx) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  // Safe ceiling for ny * max_seed_bound(y): keeps
  // scatter_sum(seed) > 200 orders of magnitude below DBL_MAX (~1.8e308).
  constexpr double kMaxSafeSeedSum = 1e100;

  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, OpId> region_for;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && op.n_regions == 1)
      region_for[op.region_id(0).v] = oi;
  }
  std::unordered_map<uint32_t, vector<OpId>> before;
  // Deduplicate identical remap index tables (e.g., all K topics in ldaK
  // share the same doc[] / w[] remap indices) and their tiled slices.
  std::map<std::pair<uint32_t, vector<int32_t>>, ValueId> remap_const_cache;
  std::map<std::tuple<uint32_t, uint32_t, uint32_t, int64_t>, ValueId>
      tile_remap_cache;
  int hoisted = 0;

  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.n_in != 1 || op.n_out != 1 || op.n_regions != 0 || op_is_pinned(op))
      continue;

    const bool is_unary_op =
        op.kind == OpKind::Unary && (UnaryOp)op.sub != UnaryOp::Not &&
        (UnaryOp)op.sub != UnaryOp::INeg && (UnaryOp)op.sub != UnaryOp::IAbs;
    const bool is_unary_kernel = op.kind == OpKind::CallKernel &&
                                 (KernelCall)op.sub == KernelCall::Forward;
    if (!is_unary_op && !is_unary_kernel) continue;

    const ValueId g_val = m.in(op, 0);
    const ValueId y = m.out(op, 0);
    if (m.type(g_val).elem != Elem::F64 || m.type(y).elem != Elem::F64 ||
        m.type(g_val).size_class != SizeClass::Static ||
        m.type(y).size_class != SizeClass::Static)
      continue;
    const int64_t ny = len(m, y);
    if (ny <= 1 || len(m, g_val) != ny || !fits_i32(ny)) continue;

    const OpId g_oi = I.def(g_val);
    if (!g_oi.valid()) continue;
    const Op g_op = m.op(g_oi);

    ValueId x;
    ValueId orig_idx;
    ValueId dyn_start;
    OpId hoist_before = oi;
    int64_t total_ny = ny;
    int64_t visited_terms = ny;
    int64_t seed_terms = ny;
    vector<int32_t> at;
    vector<uint8_t> visited_mask;
    if (g_op.kind == OpKind::Gather && !(g_op.law & kGatherRun) &&
        g_op.n_in == 2 && g_op.n_out == 1 && g_op.n_regions == 0) {
      x = m.in(g_op, 0);
      orig_idx = m.in(g_op, 1);
      if (m.type(x).elem != Elem::F64 ||
          m.type(x).size_class != SizeClass::Static || len(m, orig_idx) != ny)
        continue;
      const int64_t nx = len(m, x);
      if (nx <= 0 || !fits_i32(nx)) continue;
      const double* p = const_data(m, I, orig_idx);
      if (!p) {
        // Strip-mined tile Gather: orig_idx = Gather(kGatherRun, all_idx,
        // dyn_start) inside a positive-trip For loop where x and all_idx are
        // loop-invariant and dyn_start is affine in the loop iv with every
        // executed slice proven in bounds of all_idx.
        const OpId idx_oi = I.def(orig_idx);
        const auto rf = region_for.find(I.op_region[oi.v].v);
        if (!idx_oi.valid() || rf == region_for.end()) continue;
        const Op idx_op = m.op(idx_oi);
        if (idx_op.kind != OpKind::Gather || !(idx_op.law & kGatherRun) ||
            idx_op.n_in != 2 || idx_op.n_out != 1 || idx_op.n_regions != 0)
          continue;
        const ValueId all_idx = m.in(idx_op, 0);
        const ValueId start_v = m.in(idx_op, 1);
        const OpId loop_oi = rf->second;
        const Op loop = m.op(loop_oi);
        int64_t lo = 0, hi = -1;
        Affine a;
        if (!for_bounds(m, I, loop, &lo, &hi) || hi < lo ||
            m.region(loop, 0).args.empty() || !affine_of(m, I, start_v, &a) ||
            a.iv != m.region(loop, 0).args[0].v)
          continue;
        const RegionId body_r = I.op_region[oi.v];
        if (!I.region_of(x).valid() || I.within(I.region_of(x), body_r) ||
            !I.region_of(all_idx).valid() ||
            I.within(I.region_of(all_idx), body_r))
          continue;
        p = const_data(m, I, all_idx);
        total_ny = len(m, all_idx);
        if (!p || total_ny < ny || !fits_i32(total_ny)) continue;
        const int64_t s_lo = a.coef * lo + a.off;
        const int64_t s_hi = a.coef * hi + a.off;
        const int64_t s_min = std::min(s_lo, s_hi);
        const int64_t s_max = std::max(s_lo, s_hi);
        if (s_min < 0 || s_max + ny > total_ny) continue;
        dyn_start = start_v;
        hoist_before = loop_oi;
        const int64_t trips = hi - lo + 1;
        visited_terms =
            (ny > 0 && trips > INT64_MAX / ny) ? INT64_MAX : trips * ny;
        seed_terms = std::max(total_ny, visited_terms);
        visited_mask.assign((size_t)total_ny, 0);
        if (a.coef == 0) {
          for (int64_t k = 0; k < ny; ++k)
            visited_mask[(size_t)(a.off + k)] = 1;
        } else if (std::abs(a.coef) <= ny) {
          for (int64_t k = s_min; k < s_max + ny; ++k)
            visited_mask[(size_t)k] = 1;
        } else {
          for (int64_t t = lo; t <= hi; ++t) {
            const int64_t base = a.coef * t + a.off;
            for (int64_t k = 0; k < ny; ++k)
              visited_mask[(size_t)(base + k)] = 1;
          }
        }
      }
      at.assign((size_t)total_ny, 0);
      bool ok = true;
      for (int64_t k = 0; ok && k < total_ny; ++k) {
        if (!visited_mask.empty() && !visited_mask[(size_t)k]) continue;
        const auto j = narrow<int32_t>(p[k]);
        ok = j && *j >= 0 && *j < nx;
        if (ok) at[(size_t)k] = *j;
      }
      if (!ok) continue;
    } else if (g_op.kind == OpKind::CallKernel &&
               (KernelCall)g_op.sub == KernelCall::Forward && g_op.n_in == 1 &&
               g_op.n_out == 1 && g_op.n_regions == 0) {
      const KernelSite& gs = m.site(g_op.site_id());
      if (gs.opcode != OP_GATHER ||
          (gs.variant != 0 && gs.variant != 1 && gs.variant != 6) ||
          gs.n_in != 1 || (int64_t)gs.idata.size() != ny)
        continue;
      x = m.in(g_op, 0);
      if (m.type(x).elem != Elem::F64 ||
          m.type(x).size_class != SizeClass::Static)
        continue;
      const int64_t nx = len(m, x);
      if (nx <= 0 || !fits_i32(nx)) continue;
      at = gs.idata;
      bool ok = true;
      for (int64_t k = 0; ok && k < ny; ++k)
        ok = at[(size_t)k] >= 0 && at[(size_t)k] < nx;
      if (!ok) continue;
    } else {
      continue;
    }

    // Reverse-mode safety: hoisting regroups scatter_sum(seed[i] * f'(x[idx]))
    // into scatter_sum(seed[i]) * f'(x[j]). Inactive x has no pullback; for
    // active x, require a structurally proven upper bound on sum_i |seed[i]|
    // so scatter_sum(seed) cannot overflow DBL_MAX.
    if (I.act(x)) {
      const double sb = max_seed_bound(m, fn_idx, I, y);
      if (!std::isfinite(sb) ||
          sb * static_cast<double>(seed_terms) > kMaxSafeSeedSum)
        continue;
    }

    // Deduplicate referenced indices with O(total_ny) storage (independent of
    // source size nx) so large tables with a small repeated subset U are
    // admitted. For tiled gathers, collect only indices from actually visited
    // elements so unvisited entries of x are never evaluated.
    const int64_t nx = len(m, x);
    vector<int32_t> unique_idx;
    if (visited_mask.empty()) {
      unique_idx = at;
    } else {
      unique_idx.reserve((size_t)total_ny);
      for (int64_t k = 0; k < total_ny; ++k)
        if (visited_mask[(size_t)k]) unique_idx.push_back(at[(size_t)k]);
    }
    std::sort(unique_idx.begin(), unique_idx.end());
    unique_idx.erase(std::unique(unique_idx.begin(), unique_idx.end()),
                     unique_idx.end());
    const int64_t u_len = (int64_t)unique_idx.size();
    // Profitability: full coverage (U == nx) needs no pre-gather and wins
    // whenever U < visited_terms; partial coverage (U < nx) adds a compact
    // pre-gather and index remap, so require at least a 2x reduction
    // (2 * U <= visited_terms) to amortize the extra gather (validated on
    // ldaK2 / ldaK5 and gather-heavy models).
    if (u_len <= 0 || u_len >= visited_terms) continue;
    if (u_len < nx && u_len * 2 > visited_terms) continue;

    KernelSite new_site;
    if (is_unary_kernel) {
      const KernelSite& s = m.site(op.site_id());
      if (!is_hoistable_unary_kernel(s, u_len)) continue;
      if (!bind_kernel_site(s.opcode, s.variant, {u_len}, u_len, {}, nullptr,
                            &new_site))
        continue;
      new_site.adjoint_mask = s.adjoint_mask;
      new_site.may_throw = s.may_throw;
      new_site.primal_read_mask = s.primal_read_mask;
    }

    auto& ins_pre = before[hoist_before.v];
    ValueId unary_in = x;
    Type z_type = m.type(x);
    z_type.flags = m.type(y).flags;
    ValueId gather_idx = orig_idx;

    if (u_len < nx) {
      // Compact pre-gather on only the distinct referenced indices so that
      // unreferenced elements of x are never evaluated by the unary op.
      bool is_run = true;
      for (int64_t k = 1; is_run && k < u_len; ++k)
        is_run = unique_idx[(size_t)k] == unique_idx[0] + k;

      Type u_type = Type::vec((int32_t)u_len, Elem::F64);
      u_type.flags = m.type(g_val).flags;
      const ValueId u_val = add_value(m, u_type);
      if (is_run) {
        const double start_d = (double)unique_idx[0];
        const auto c_start = new_const(m, Type::scalar(Elem::I32), &start_d);
        ins_pre.push_back(c_start.first);
        ins_pre.push_back(add_op(m, OpKind::Gather, 0, {x, c_start.second},
                                 {u_val}, 0, kGatherRun, 0));
      } else {
        vector<double> uniq_d((size_t)u_len);
        for (int64_t k = 0; k < u_len; ++k)
          uniq_d[(size_t)k] = (double)unique_idx[(size_t)k];
        const auto c_uniq =
            new_const(m, Type::vec((int32_t)u_len, Elem::I32), uniq_d.data());
        ins_pre.push_back(c_uniq.first);
        ins_pre.push_back(
            add_op(m, OpKind::Gather, 0, {x, c_uniq.second}, {u_val}, 0, 0, 0));
      }

      unary_in = u_val;
      z_type = Type::vec((int32_t)u_len, Elem::F64);
      z_type.flags = m.type(y).flags;

      vector<int32_t> remap_i((size_t)total_ny, 0);
      for (int64_t k = 0; k < total_ny; ++k) {
        if (!visited_mask.empty() && !visited_mask[(size_t)k]) continue;
        const auto it = std::lower_bound(unique_idx.begin(), unique_idx.end(),
                                         at[(size_t)k]);
        remap_i[(size_t)k] = (int32_t)(it - unique_idx.begin());
      }
      ValueId& c_remap_val = remap_const_cache[{hoist_before.v, remap_i}];
      if (!c_remap_val.valid()) {
        vector<double> remap_d(remap_i.begin(), remap_i.end());
        const auto c_remap = new_const(
            m, Type::vec((int32_t)total_ny, Elem::I32), remap_d.data());
        ins_pre.push_back(c_remap.first);
        c_remap_val = c_remap.second;
      }
      if (dyn_start.valid()) {
        ValueId& tile_remap = tile_remap_cache[{
            I.op_region[oi.v].v, c_remap_val.v, dyn_start.v, ny}];
        if (!tile_remap.valid()) {
          tile_remap = add_value(m, Type::vec((int32_t)ny, Elem::I32));
          before[oi.v].push_back(add_op(m, OpKind::Gather, 0,
                                        {c_remap_val, dyn_start}, {tile_remap},
                                        0, kGatherRun, 0));
        }
        gather_idx = tile_remap;
      } else {
        gather_idx = c_remap_val;
      }
    } else if (!gather_idx.valid()) {
      vector<double> idx_d((size_t)ny);
      for (int64_t k = 0; k < ny; ++k) idx_d[(size_t)k] = (double)at[(size_t)k];
      const auto c_idx =
          new_const(m, Type::vec((int32_t)ny, Elem::I32), idx_d.data());
      ins_pre.push_back(c_idx.first);
      gather_idx = c_idx.second;
    }

    const ValueId z_val = add_value(m, z_type);
    if (is_unary_op) {
      ins_pre.push_back(add_op(m, OpKind::Unary, op.sub, {unary_in}, {z_val},
                               op.aux, op.law,
                               (uint8_t)(op.flags & ~kMayThrow)));
    } else {
      m.sites.push_back(std::move(new_site));
      const uint32_t site_id = (uint32_t)m.sites.size() - 1;
      ins_pre.push_back(add_op(m, OpKind::CallKernel,
                               (uint16_t)KernelCall::Forward, {unary_in},
                               {z_val}, site_id, 0, 0));
    }

    set_ins(m, oi, {z_val, gather_idx});
    Op g = m.op(oi);
    g.kind = OpKind::Gather;
    g.sub = 0;
    g.aux = 0;
    g.law = 0;
    g.flags = (uint8_t)(g.flags & ~kMayThrow);
    m.replace_op(oi, g);
    ++hoisted;
  }

  if (!before.empty()) {
    for (RegionId r : I.regions) {
      vector<OpId> out;
      out.reserve(m.region(r).ops.size());
      for (OpId oi : m.region(r).ops) {
        const auto it = before.find(oi.v);
        if (it != before.end())
          out.insert(out.end(), it->second.begin(), it->second.end());
        out.push_back(oi);
      }
      m.region(r).ops = std::move(out);
    }
    pass_dce_and_cleanup(m, fn_idx);
  }
  return hoisted;
}

int pass_lower_pow_int(Module& m, uint32_t fn_idx) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  // Thresholds tuned against scalar JIT inlining vs kernel-call overhead:
  // lengths < 4 stay scalarized inline in JIT, while exponents <= 32 bound
  // binary exponentiation to <= 5 squarings + <= 5 multiplies per element
  // (measured on dogs_nonhierarchical and polynomial-power models).
  constexpr int64_t kPowIntMinLen = 4;
  constexpr int kPowIntMaxExp = 32;
  const FnInfo I = analyze(m, fn_idx);
  int lowered = 0;

  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.n_in != 2 || op.n_out != 1 || op.n_regions != 0 || op_is_pinned(op))
      continue;

    if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Pow)
      continue;
    const uint8_t pow_law = op.law;
    const uint8_t adj_mask = 0x1;

    const ValueId a = m.in(op, 0);
    const ValueId b = m.in(op, 1);
    const ValueId y = m.out(op, 0);
    if (m.type(a).elem != Elem::F64 || m.type(b).elem != Elem::F64 ||
        m.type(y).elem != Elem::F64 ||
        m.type(a).size_class != SizeClass::Static ||
        m.type(b).size_class != SizeClass::Static ||
        m.type(y).size_class != SizeClass::Static)
      continue;
    const int64_t ny = len(m, y);
    const int64_t na = len(m, a);
    const int64_t nb = len(m, b);
    if (ny < kPowIntMinLen || na != ny || (nb != ny && nb != 1)) continue;
    if (I.act(b)) continue;

    const double* bp = const_data(m, I, b);
    if (!bp) continue;
    vector<int32_t> exps((size_t)nb);
    bool ok = true;
    for (int64_t k = 0; ok && k < nb; ++k) {
      const double d = bp[k];
      if (!(d >= 0.0 && d <= (double)kPowIntMaxExp && std::floor(d) == d)) {
        ok = false;
      } else {
        exps[(size_t)k] = (int32_t)d;
      }
    }
    if (!ok) continue;

    // Variant layout: bit 0 = scalar exponent broadcast, bits 1..2 = full
    // PowZeroBaseLaw (kPowZeroBaseGuarded / Scalar / Matrix).
    const uint8_t variant =
        (uint8_t)((nb == 1 ? 1u : 0u) | ((pow_law & 0x3u) << 1));
    KernelSite s;
    if (!bind_kernel_site(OP_POW_INT, variant, {ny}, ny, std::move(exps),
                          nullptr, &s))
      continue;
    s.adjoint_mask = I.act(a) ? adj_mask : 0;
    s.may_throw = false;
    s.primal_read_mask = 0x1;
    m.sites.push_back(std::move(s));

    set_ins(m, oi, {a});
    Op k = m.op(oi);
    k.kind = OpKind::CallKernel;
    k.sub = (uint16_t)KernelCall::Forward;
    k.aux = (uint32_t)m.sites.size() - 1;
    k.law = 0;
    k.flags = (uint8_t)(k.flags & ~kMayThrow);
    m.replace_op(oi, k);
    ++lowered;
  }

  return lowered;
}

// A Gather of an active real container at constant indices
// becomes a call of the OP_GATHER kernel, which the graph engine ran for
// the same op. The forward copies the same elements. The kernel's pullback
// adds the adjoints that one source element receives in ascending order,
// in a register over each run of equal indices, or by scatter_add's
// compensated sum when the indices outnumber the source 32 to 1
// (gather_bwd); the Gather's pullback adds them one at a time in descending
// order. The kernel reads its indices as integers and does not check them,
// so every index must be in range, and the call cannot throw.
//
// It runs last, after every pass that reads a Gather (GLM fusion, the run
// dots, CSE and the loop vectorizer). A short Gather stays: generated code
// copies a few elements faster than it calls a kernel.
int pass_gather_kernels(Module& m, uint32_t fn_idx) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;
  constexpr int64_t kMinLen = 16;
  // Each call counts toward the generated code's limit on kernel calls
  // outside loops; a few hundred long gathers are far below it.
  constexpr int kMaxCalls = 256;
  const FnInfo I = analyze(m, fn_idx);
  std::unordered_map<uint32_t, OpId> region_for;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && op.n_regions == 1)
      region_for[op.region_id(0).v] = oi;
  }
  std::unordered_map<uint32_t, vector<OpId>> before;
  vector<std::pair<uint32_t, uint32_t>> emitted_sites;
  vector<OpId> deferred_tails;
  std::unordered_set<uint32_t> comp_sources;
  int n = 0;
  bool any_tiled = false;
  auto try_lower_gather = [&](OpId oi, bool force_comp_tail) -> void {
    if (n >= kMaxCalls) return;
    const Op op = m.op(oi);
    if (op.kind != OpKind::Gather || (op.law & kGatherRun) || op.n_in != 2 ||
        op.n_out != 1 || op.n_regions != 0)
      return;
    const ValueId x = m.in(op, 0), idx = m.in(op, 1), y = m.out(op, 0);
    const int64_t size = len(m, x), ny = len(m, y);
    if (m.type(x).elem != Elem::F64 || m.type(y).elem != Elem::F64 ||
        !I.act(x) || len(m, idx) != ny || !fits_i32(size))
      return;
    if (!force_comp_tail && ny < kMinLen) {
      if (ny >= 2) deferred_tails.push_back(oi);
      return;
    }
    if (force_comp_tail && (ny < 2 || !comp_sources.count(x.v))) return;
    ValueId dyn_start;
    int64_t total_ny = ny;
    int64_t tile_lo = 0, tile_hi = 0;
    Affine tile_affine{};
    const double* p = const_data(m, I, idx);
    if (!p) {
      if (force_comp_tail) return;
      // Tiled Gather: idx = Gather(kGatherRun, all_idx, dyn_start) inside a
      // static-bounds For loop where dyn_start is affine in the loop iv and
      // proven in [0, total_ny - ny] for every trip.
      const OpId idx_oi = I.def(idx);
      const auto rf = region_for.find(I.op_region[oi.v].v);
      if (!idx_oi.valid() || rf == region_for.end()) return;
      const Op idx_op = m.op(idx_oi);
      if (idx_op.kind != OpKind::Gather || !(idx_op.law & kGatherRun) ||
          idx_op.n_in != 2 || idx_op.n_out != 1 || idx_op.n_regions != 0)
        return;
      const ValueId all_idx = m.in(idx_op, 0);
      const ValueId start_v = m.in(idx_op, 1);
      const Op loop = m.op(rf->second);
      int64_t lo = 0, hi = -1;
      Affine a;
      if (!for_bounds(m, I, loop, &lo, &hi) || hi < lo ||
          m.region(loop, 0).args.empty() || !affine_of(m, I, start_v, &a) ||
          a.iv != m.region(loop, 0).args[0].v)
        return;
      p = const_data(m, I, all_idx);
      total_ny = len(m, all_idx);
      if (!p || total_ny < ny || !fits_i32(total_ny)) return;
      const int64_t s_lo = a.coef * lo + a.off;
      const int64_t s_hi = a.coef * hi + a.off;
      const int64_t s_min = std::min(s_lo, s_hi);
      const int64_t s_max = std::max(s_lo, s_hi);
      if (s_min < 0 || s_max + ny > total_ny) return;
      dyn_start = start_v;
      tile_lo = lo;
      tile_hi = hi;
      tile_affine = a;
    }
    vector<int32_t> at((size_t)total_ny);
    bool ok = true;
    for (int64_t k = 0; ok && k < total_ny; ++k) {
      const auto j = narrow<int32_t>(p[k]);
      ok = j && *j >= 0 && *j < size;
      if (ok) at[(size_t)k] = *j;
    }
    if (!ok) return;
    // A contiguous ascending run stays a Gather with kGatherRun (memcpy in
    // Fwd, contiguous add in Bwd) instead of paying indirect OP_GATHER.
    if (!dyn_start.valid()) {
      bool run = true;
      for (int64_t k = 1; run && k < ny; ++k) run = at[(size_t)k] == at[0] + k;
      if (run) {
        const double start_val = (double)at[0];
        const auto c = new_const(m, Type::scalar(Elem::I32), &start_val);
        before[oi.v].push_back(c.first);
        set_ins(m, oi, {x, c.second});
        Op g = m.op(oi);
        g.law |= kGatherRun;
        g.flags = (uint8_t)(g.flags & ~kMayThrow);
        m.replace_op(oi, g);
        return;
      }
    }
    bool all_same = true;
    bool has_adj_dup = false;
    for (int64_t k = 1; k < total_ny; ++k) {
      if (at[(size_t)k] != at[0]) all_same = false;
      if (at[(size_t)k] == at[(size_t)(k - 1)]) has_adj_dup = true;
    }
    // Keep short standalone all-equal (scalar-spread) static Gathers as IR
    // Gather so reverse AD preserves descending scatter order (kDescending);
    // OP_GATHER accumulates in ascending order. Defer them in case the same
    // source also has a compensated OP_GATHER (e.g. a strip-mined loop tail).
    if (!force_comp_tail && !dyn_start.valid() && all_same &&
        ny <= kPlainSumMax) {
      deferred_tails.push_back(oi);
      return;
    }

    // Choose compensated scatter_add (variant 6 static / variant 5 tiled)
    // whenever total visited elements exceed kPlainSumMax * size OR any single
    // source element is visited more than kPlainSumMax times across all trips.
    const int64_t trips = dyn_start.valid() ? (tile_hi - tile_lo + 1) : 1;
    const int64_t visited_total =
        (ny > 0 && trips > INT64_MAX / ny) ? INT64_MAX : trips * ny;
    bool needs_scatter = force_comp_tail || visited_total > kPlainSumMax * size;
    if (!needs_scatter) {
      int64_t max_mult = 0;
      const auto scan_max_mult = [&](const vector<int32_t>& vals) {
        if (size <= (int64_t)vals.size()) {
          vector<int32_t> counts((size_t)size, 0);
          for (int32_t idx_v : vals)
            max_mult = std::max<int64_t>(max_mult, ++counts[(size_t)idx_v]);
        } else {
          vector<int32_t> sorted = vals;
          std::sort(sorted.begin(), sorted.end());
          int64_t run_len = 0;
          for (size_t k = 0; k < sorted.size(); ++k) {
            run_len = (k > 0 && sorted[k] == sorted[k - 1]) ? run_len + 1 : 1;
            if (run_len > max_mult) max_mult = run_len;
          }
        }
      };
      if (!dyn_start.valid() ||
          (tile_affine.coef == ny && tile_affine.off == -tile_lo * ny &&
           visited_total == total_ny)) {
        scan_max_mult(at);
      } else if (visited_total <= 1000000) {
        if (size <= visited_total) {
          vector<int32_t> counts((size_t)size, 0);
          for (int64_t t = tile_lo; t <= tile_hi; ++t) {
            const int64_t base = tile_affine.coef * t + tile_affine.off;
            for (int64_t k = 0; k < ny; ++k)
              max_mult = std::max<int64_t>(
                  max_mult, ++counts[(size_t)at[(size_t)(base + k)]]);
          }
        } else {
          vector<int32_t> visited;
          visited.reserve((size_t)visited_total);
          for (int64_t t = tile_lo; t <= tile_hi; ++t) {
            const int64_t base = tile_affine.coef * t + tile_affine.off;
            for (int64_t k = 0; k < ny; ++k)
              visited.push_back(at[(size_t)(base + k)]);
          }
          scan_max_mult(visited);
        }
      } else {
        needs_scatter = true;
      }
      if (max_mult > kPlainSumMax) needs_scatter = true;
    }

    KernelSite s;
    const uint8_t variant = dyn_start.valid()
                                ? (needs_scatter ? 5 : (has_adj_dup ? 3 : 4))
                                : (needs_scatter ? 6 : (has_adj_dup ? 0 : 1));
    const vector<int64_t> in_lens =
        dyn_start.valid() ? vector<int64_t>{size, 1} : vector<int64_t>{size};
    if (!bind_kernel_site(OP_GATHER, variant, in_lens, ny, std::move(at),
                          nullptr, &s))
      return;
    s.adjoint_mask = 0x1;
    s.may_throw = false;
    m.sites.push_back(std::move(s));
    if (dyn_start.valid()) {
      set_ins(m, oi, {x, dyn_start});
      any_tiled = true;
    }
    Op g = m.op(oi);
    g.kind = OpKind::CallKernel;
    g.sub = (uint16_t)KernelCall::Forward;
    g.n_in = dyn_start.valid() ? 2 : 1;
    g.aux = (uint32_t)m.sites.size() - 1;
    g.law = 0;
    g.flags = (uint8_t)(g.flags & ~kMayThrow);
    m.replace_op(oi, g);
    emitted_sites.push_back({x.v, g.aux});
    if (variant == 5 || variant == 6) comp_sources.insert(x.v);
    ++n;
  };
  for (OpId oi : I.ops) {
    if (n >= kMaxCalls) break;
    try_lower_gather(oi, false);
  }
  // If any OP_GATHER targeting source `x` uses compensated scatter (variant 5
  // or 6), lower deferred short/all-same static tails targeting `x` and promote
  // every other OP_GATHER targeting `x` to compensated scatter so they share
  // compensation cleanly across tile/tail boundaries.
  if (!comp_sources.empty()) {
    for (OpId oi : deferred_tails) {
      if (n >= kMaxCalls) break;
      try_lower_gather(oi, true);
    }
    for (const auto& [xv, site_idx] : emitted_sites) {
      if (!comp_sources.count(xv)) continue;
      KernelSite& s = m.sites[site_idx];
      if (s.variant == 0 || s.variant == 1)
        s.variant = 6;
      else if (s.variant == 3 || s.variant == 4)
        s.variant = 5;
    }
  }
  if (!before.empty()) {
    for (RegionId r : I.regions) {
      vector<OpId> out;
      out.reserve(m.region(r).ops.size());
      for (OpId oi : m.region(r).ops) {
        const auto it = before.find(oi.v);
        if (it != before.end())
          out.insert(out.end(), it->second.begin(), it->second.end());
        out.push_back(oi);
      }
      m.region(r).ops = std::move(out);
    }
  }
  if (any_tiled) pass_dce_and_cleanup(m, fn_idx);
  return n;
}

std::pair<ValueId, ValueId> pass_detail_emit_twosum_step(Builder& b,
                                                         ValueId sum,
                                                         ValueId comp,
                                                         ValueId term) {
  return emit_twosum_step(b, sum, comp, term);
}
namespace {
bool try_elementwise_kernel_op(const Module& m, const FnInfo& I, const Op& op,
                               OpKind* out_kind, uint16_t* out_sub) {
  if (op.kind != OpKind::CallKernel ||
      (KernelCall)op.sub != KernelCall::Forward || op_is_pinned(op) ||
      op.n_out != 1 || op.n_regions != 0)
    return false;
  const KernelSite& s = m.site(op.site_id());
  if (s.stateful || s.make_state != nullptr || s.dyn_lengths != 0 ||
      s.dyn_extent_in >= 0)
    return false;
  for (int k = 0; k < op.n_in; ++k) {
    if (I.act(m.in(op, k)) && ((s.adjoint_mask >> k) & 1u) == 0) return false;
  }
  if (op.n_in == 2) {
    if (s.opcode == OP_ADD) {
      *out_kind = OpKind::Binary;
      *out_sub = (uint16_t)BinaryOp::Add;
      return true;
    }
    if (s.opcode == OP_SUB) {
      *out_kind = OpKind::Binary;
      *out_sub = (uint16_t)BinaryOp::Sub;
      return true;
    }
    if (s.opcode == OP_MUL) {
      *out_kind = OpKind::Binary;
      *out_sub = (uint16_t)BinaryOp::Mul;
      return true;
    }
  } else if (op.n_in == 1 && s.opcode == OP_NEG) {
    *out_kind = OpKind::Unary;
    *out_sub = (uint16_t)UnaryOp::Neg;
    return true;
  }
  return false;
}

bool is_pure_elementwise_producer(const Module& m, const FnInfo& I,
                                  const Op& op) {
  OpKind ek;
  uint16_t es;
  if (try_elementwise_kernel_op(m, I, op, &ek, &es)) return true;
  if (op_is_pinned(op) || op.n_regions != 0 || op.n_out != 1 ||
      calls_checked_math(op))
    return false;
  switch (op.kind) {
    case OpKind::Unary:
      if (op.n_in != 1) return false;
      if ((UnaryOp)op.sub == UnaryOp::Log1p && op.aux == kLog1pChecked)
        return false;
      return true;
    case OpKind::Binary: {
      if (op.n_in != 2) return false;
      const auto b = (BinaryOp)op.sub;
      return b != BinaryOp::IDiv && b != BinaryOp::IMod &&
             b != BinaryOp::TripCount;
    }
    case OpKind::Ternary:
      return op.n_in == 3;
    case OpKind::Broadcast:
      return op.n_in == 1;
    case OpKind::Select:
      return op.n_in == 3;
    case OpKind::Cast:
      return op.n_in == 1 && (CastOp)op.sub == CastOp::ToF64;
    default:
      return false;
  }
}

bool is_cheap_algebraic_producer(const Module& m, const FnInfo& I,
                                 const Op& op) {
  OpKind ek;
  uint16_t es;
  if (try_elementwise_kernel_op(m, I, op, &ek, &es)) return true;
  switch (op.kind) {
    case OpKind::Binary: {
      const auto b = (BinaryOp)op.sub;
      return b == BinaryOp::Add || b == BinaryOp::Sub || b == BinaryOp::Mul ||
             b == BinaryOp::Div;
    }
    case OpKind::Unary: {
      const auto u = (UnaryOp)op.sub;
      return u == UnaryOp::Neg || u == UnaryOp::Square || u == UnaryOp::Fabs;
    }
    case OpKind::Broadcast:
      return true;
    case OpKind::Ternary:
      return (TernaryOp)op.sub == TernaryOp::Fma;
    default:
      return false;
  }
}
}  // namespace

int pass_fuse_elementwise_into_loops(Module& m, uint32_t fn_idx,
                                     const PassOptions& /*opt*/,
                                     PassStats* stats) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  constexpr int kMaxRounds = 6;
  constexpr int kMaxFusedOps = 16;
  // Covers 2-phase speculative checked loops (check-scan + up to 2 cold-reject
  // Extracts + 1-2 body loops after data-partitioning).
  constexpr uint32_t kMaxCheapUses = 5;

  int total_substituted = 0;
  std::unordered_map<uint32_t, uint32_t> extract_root;
  std::unordered_map<uint32_t, int> root_fused_ops;

  auto root_of = [&](uint32_t v) -> uint32_t {
    auto it = extract_root.find(v);
    return it != extract_root.end() ? it->second : v;
  };

  for (int round = 0; round < kMaxRounds; ++round) {
    const FnInfo I = analyze(m, fn_idx);
    const StageMap stage(m, fn_idx);

    // Map each eligible Extract OpId -> its producer OpId.
    std::unordered_map<uint32_t, OpId> subst_ext;
    std::unordered_set<uint32_t> affected_regions;
    int round_producers = 0;

    for (OpId prod_oi : I.ops) {
      const Op prod = m.op(prod_oi);
      if (!is_pure_elementwise_producer(m, I, prod)) continue;

      const ValueId vec = m.out(prod, 0);
      const Type vt = m.type(vec);
      if (vt.size_class != SizeClass::Static || vt.rank != 1 ||
          vt.elem != Elem::F64)
        continue;
      const int64_t vec_len = vt.size();
      if (vec_len <= 1) continue;

      // Never un-hoist Stage::Data or Stage::Build vectors into runtime loops.
      if (stage.of(vec).kind != Stage::Gradient) continue;

      const uint32_t n_uses = I.n_uses(vec);
      if (n_uses == 0) continue;
      const bool is_div =
          prod.kind == OpKind::Binary && (BinaryOp)prod.sub == BinaryOp::Div;
      if (is_div) {
        // Never duplicate Div widely (cap at 2 uses, e.g. check + body loop).
        // When active, require a statically proven strictly non-zero
        // denominator so fusing into partial-lane loops cannot drop 0/0 = NaN
        // singular pullbacks on unextracted lanes.
        if (n_uses > 2) continue;
        if (I.act(vec)) {
          const ValueId den = m.in(prod, 1);
          const bool nonzero =
              prove_bound_at(m, I, prod_oi, den, /*is_lower=*/true, 0.0,
                             /*strict=*/true) ||
              prove_bound_at(m, I, prod_oi, den, /*is_lower=*/false, 0.0,
                             /*strict=*/true);
          if (!nonzero) continue;
        }
      } else if (n_uses > 1) {
        if (n_uses > kMaxCheapUses || !is_cheap_algebraic_producer(m, I, prod))
          continue;
      }

      // Verify every operand of `prod` is scalar (len == 1) or a matching
      // static rank-1 vector of length `vec_len`.
      bool ins_ok = true;
      bool has_vec_in = false;
      for (int k = 0; k < prod.n_in; ++k) {
        const ValueId in_k = m.in(prod, k);
        const Type it = m.type(in_k);
        if (it.size_class != SizeClass::Static) {
          ins_ok = false;
          break;
        }
        const int64_t in_len = it.size();
        if (in_len == 1) continue;
        if (it.rank == 1 && in_len == vec_len) {
          has_vec_in = true;
          continue;
        }
        ins_ok = false;
        break;
      }
      if (!ins_ok) continue;
      if (prod.kind == OpKind::Broadcast &&
          (m.type(m.in(prod, 0)).elem != Elem::F64 ||
           len(m, m.in(prod, 0)) != 1))
        continue;

      const RegionId def_r = I.op_region[prod_oi.v];
      const auto uses = I.users[vec.v];
      if (uses.size() != n_uses) continue;

      // Zero-buffer guarantee: ALL uses of `vec` must be Extract(vec, {idx})
      // inside a single non-nested For loop (trip_count <= vec_len) nested
      // under `def_r` via at most `If` regions (never an enclosing second
      // loop or While).
      bool all_uses_ok = true;
      for (const auto& [use_oi, op_idx] : uses) {
        if (op_idx != 0) {
          all_uses_ok = false;
          break;
        }
        const Op ext = m.op(use_oi);
        if (ext.kind != OpKind::Extract || ext.n_in != 2 || ext.n_out != 1) {
          all_uses_ok = false;
          break;
        }
        const ValueId ext_out = m.out(ext, 0);
        if (m.type(ext_out).elem != Elem::F64 || len(m, ext_out) != 1 ||
            len(m, m.in(ext, 1)) != 1) {
          all_uses_ok = false;
          break;
        }
        // If Extract may throw, refuse unless at least one child Extract will
        // carry the exact same bounds check (e.g. never drop check on
        // Broadcast).
        if ((ext.flags & kMayThrow) != 0 && !has_vec_in) {
          all_uses_ok = false;
          break;
        }
        if (root_fused_ops[root_of(ext_out.v)] >= kMaxFusedOps) {
          all_uses_ok = false;
          break;
        }

        // Walk from `use_r` up to `def_r`: require exactly ONE enclosing For
        // loop and no other loops (For/While).
        RegionId r = I.op_region[use_oi.v];
        OpId loop_oi{};
        bool path_ok = true;
        while (r.valid() && r != def_r) {
          const OpId owner = I.region_owner[r.v];
          if (!owner.valid()) {
            path_ok = false;
            break;
          }
          const Op oop = m.op(owner);
          if (oop.kind == OpKind::For) {
            if (loop_oi.valid()) {
              path_ok = false;
              break;
            }
            loop_oi = owner;
          } else if (oop.kind != OpKind::If) {
            path_ok = false;
            break;
          }
          r = I.region_parent[r.v];
        }
        if (!path_ok || r != def_r || !loop_oi.valid()) {
          all_uses_ok = false;
          break;
        }
        // Keep CallKernel elementwise fusion out of loops with value-producing
        // If branches so scalar adjoints stay on the loop's compensated path
        // rather than splitting across uncompensated branch accumulations.
        if (prod.kind == OpKind::CallKernel) {
          const RegionId lbody = m.op(loop_oi).region_id(0);
          bool has_val_if = I.op_region[use_oi.v] != lbody;
          if (!has_val_if) {
            for (OpId boi : m.region(lbody).ops) {
              const Op bop = m.op(boi);
              if (bop.kind == OpKind::If && bop.n_out > 0) {
                has_val_if = true;
                break;
              }
            }
          }
          if (has_val_if) {
            all_uses_ok = false;
            break;
          }
        }
        int64_t lo = 0, hi = -1;
        if (!for_bounds(m, I, m.op(loop_oi), &lo, &hi)) {
          all_uses_ok = false;
          break;
        }
        const int64_t trips = (hi >= lo) ? (hi - lo + 1) : 0;
        if (trips > vec_len) {
          all_uses_ok = false;
          break;
        }
      }
      if (!all_uses_ok) continue;

      for (const auto& [use_oi, _] : uses) {
        subst_ext[use_oi.v] = prod_oi;
        affected_regions.insert(I.op_region[use_oi.v].v);
      }
      ++round_producers;
    }

    if (round_producers == 0) break;

    for (uint32_t rv : affected_regions) {
      const RegionId r{rv};
      const vector<OpId> old_ops = std::move(m.region(r).ops);
      m.region(r).ops.clear();
      m.region(r).ops.reserve(old_ops.size() + 8);
      Builder b(m);
      b.set_region(r);

      for (OpId oi : old_ops) {
        auto it = subst_ext.find(oi.v);
        if (it == subst_ext.end()) {
          m.region(r).ops.push_back(oi);
          continue;
        }
        const Op ext = m.op(oi);
        const Op prod = m.op(it->second);
        const ValueId idx = m.in(ext, 1);
        const ValueId ext_out = m.out(ext, 0);
        const uint8_t ext_flags = (uint8_t)(ext.flags & kMayThrow);
        const uint32_t root = root_of(ext_out.v);
        ++root_fused_ops[root];

        if (prod.kind == OpKind::Broadcast) {
          b.emit(OpKind::Copy, 0, {m.in(prod, 0)}, {ext_out}, 0u, 0u, 0u);
          continue;
        }

        vector<ValueId> new_ins;
        new_ins.reserve((size_t)prod.n_in);
        for (int k = 0; k < prod.n_in; ++k) {
          const ValueId in_k = m.in(prod, k);
          if (len(m, in_k) == 1) {
            new_ins.push_back(in_k);
            continue;
          }
          // Deduplicate identical vector operand within the same producer op
          // (e.g. x * x).
          ValueId reused{};
          for (int j = 0; j < k; ++j) {
            if (m.in(prod, j) == in_k) {
              reused = new_ins[(size_t)j];
              break;
            }
          }
          if (reused.valid()) {
            new_ins.push_back(reused);
            continue;
          }
          Type et = Type::scalar(m.type(in_k).elem);
          et.flags = (uint8_t)(m.type(in_k).flags & (kStaticVar | kData));
          const ValueId e =
              b.emit1(OpKind::Extract, 0, {in_k, idx}, et, 0u, 0u, ext_flags);
          extract_root[e.v] = root;
          new_ins.push_back(e);
        }
        OpKind emit_kind = prod.kind;
        uint16_t emit_sub = prod.sub;
        uint32_t emit_aux = prod.aux;
        uint8_t emit_law = prod.law;
        uint8_t emit_flags = prod.flags;
        if (try_elementwise_kernel_op(m, I, prod, &emit_kind, &emit_sub)) {
          emit_aux = 0u;
          emit_law = 0u;
          emit_flags = 0u;
        }
        b.emit(emit_kind, emit_sub, new_ins, {ext_out}, emit_aux, emit_law,
               emit_flags);
      }
    }

    total_substituted += round_producers;
    // Eliminate the now-dead producer vectors (and fold Broadcast Copies) so
    // the next round sees exact updated use counts for upstream producers.
    pass_dce_and_cleanup(m, fn_idx, stats);
  }

  if (total_substituted > 0) {
    mark_block_loops(m, fn_idx);
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "fuse_elementwise_into_loops");
  }
  return total_substituted;
}

int pass_hoist_loop_inv_div(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd ||
      role == FunctionRole::Callback)
    return 0;

  const FnInfo I = analyze(m, fn_idx);
  int hoisted = 0;

  // Rewriting `x / d` to `x * (1 / d)` can change the quotient by up to 1 ULP
  // (e.g., `49.0 / 49.0 = 1.0` vs `49.0 * (1 / 49.0) = 0.9999999999999999`).
  // Only allow the rewrite when every transitive user of the quotient stays
  // inside `body`, flows solely through smooth finite-value arithmetic (never
  // comparisons, branches, rejections, casts, indices, memory stores, or
  // boundary poles like log1m / unchecked log1p), and terminates in TargetAdd.
  auto div_uses_only_smooth_lp = [&](RegionId body, ValueId q) -> bool {
    vector<ValueId> worklist{q};
    std::unordered_set<uint32_t> seen{q.v};
    bool reached_target = false;
    while (!worklist.empty()) {
      const ValueId cur = worklist.back();
      worklist.pop_back();
      if (cur.v >= I.uses.size() || I.n_uses(cur) != I.users[cur.v].size())
        return false;
      for (const auto& u : I.users[cur.v]) {
        const OpId uoi = u.first;
        const int arg_idx = u.second;
        if (!uoi.valid() || I.op_region[uoi.v] != body) return false;
        const Op uop = m.op(uoi);
        if (uop.kind == OpKind::TargetAdd) {
          reached_target = true;
          continue;
        }
        if (op_is_pinned(uop) || uop.n_out != 1) return false;
        bool ok = false;
        switch (uop.kind) {
          case OpKind::Binary: {
            switch ((BinaryOp)uop.sub) {
              case BinaryOp::Add:
              case BinaryOp::Sub:
              case BinaryOp::Mul:
              case BinaryOp::Fmax:
              case BinaryOp::Fmin:
              case BinaryOp::Hypot:
              case BinaryOp::LogSumExp:
                ok = true;
                break;
              case BinaryOp::Div:
                ok = (arg_idx == 0);
                break;
              default:
                ok = false;
                break;
            }
            break;
          }
          case OpKind::Ternary:
            ok = ((TernaryOp)uop.sub == TernaryOp::Fma);
            break;
          case OpKind::Unary: {
            switch ((UnaryOp)uop.sub) {
              case UnaryOp::Neg:
              case UnaryOp::Fabs:
              case UnaryOp::Square:
              case UnaryOp::Log1pExp:
              case UnaryOp::InvLogit:
              case UnaryOp::Erf:
              case UnaryOp::Erfc:
              case UnaryOp::Tanh:
              case UnaryOp::Sin:
              case UnaryOp::Cos:
                ok = true;
                break;
              // exp, expm1, cosh and sinh overflow near 710, so one ULP can
              // turn a finite term into inf: 1e-308 * exp(y / s) at
              // y = 408.42642439962145, s = 0.575424586962251 is finite,
              // and inf with y * (1 / s).
              case UnaryOp::Log1p:
                // Exclude poles near -1.0 (e.g. -49.0 / 49.0 = -1.0).
                ok = prove_bound_at(m, I, uoi, m.in(uop, 0), /*is_lower=*/true,
                                    0.0, /*strict=*/false);
                break;
              default:
                ok = false;
                break;
            }
            break;
          }
          case OpKind::Select:
            // Only value arms (1 or 2), never the predicate (0).
            ok = (uop.n_in == 3 && arg_idx != 0);
            break;
          default:
            ok = false;
            break;
        }
        if (!ok) return false;
        const ValueId out = m.out(uop, 0);
        if (seen.insert(out.v).second) worklist.push_back(out);
      }
    }
    return reached_target;
  };

  auto is_hoistable_div = [&](RegionId body, OpId boi) -> bool {
    const Op bop = m.op(boi);
    if (bop.kind != OpKind::Binary || (BinaryOp)bop.sub != BinaryOp::Div ||
        (bop.flags & kMayThrow) != 0 || bop.n_in != 2 || bop.n_out != 1)
      return false;
    const ValueId x = m.in(bop, 0);
    const ValueId d = m.in(bop, 1);
    if (m.type(d).elem != Elem::F64 ||
        m.type(d).size_class != SizeClass::Static || m.type(d).size() != 1 ||
        m.type(x).elem != Elem::F64 ||
        m.type(x).size_class != SizeClass::Static || m.type(x).size() != 1 ||
        I.within(I.region_of(d), body) || !I.within(I.region_of(x), body))
      return false;
    return div_uses_only_smooth_lp(body, m.out(bop, 0));
  };

  std::function<void(RegionId)> walk = [&](RegionId r) {
    const vector<OpId> orig_ops = m.region(r).ops;
    // First check whether any For loop in this region has hoistable Divs.
    bool region_changed = false;
    for (OpId oi : orig_ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::For && op.n_out == 0 && op.n_regions == 1 &&
          (op.law & kForBlock) != 0 && (op.law & kForReverse) == 0 &&
          (op.law & kLoopPushTrip) == 0 &&
          m.region(op.region_id(0)).args.size() == 1 &&
          m.region(op.region_id(0)).ops.size() <= 64) {
        const RegionId body = op.region_id(0);
        for (OpId boi : m.region(body).ops) {
          if (is_hoistable_div(body, boi)) {
            region_changed = true;
            break;
          }
        }
      }
      if (region_changed) break;
    }

    if (!region_changed) {
      for (OpId oi : orig_ops) {
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
      return;
    }

    m.region(r).ops.clear();
    Builder b(m);
    b.set_region(r);

    for (OpId oi : orig_ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::For || op.n_out != 0 || op.n_regions != 1 ||
          (op.law & kForBlock) == 0 || (op.law & kForReverse) != 0 ||
          (op.law & kLoopPushTrip) != 0 ||
          m.region(op.region_id(0)).args.size() != 1 ||
          m.region(op.region_id(0)).ops.size() > 64) {
        m.region(r).ops.push_back(oi);
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
        continue;
      }

      const RegionId body = op.region_id(0);
      vector<ValueId> denoms;
      std::unordered_set<uint32_t> safe_divs;
      for (OpId boi : m.region(body).ops) {
        if (is_hoistable_div(body, boi)) {
          safe_divs.insert(boi.v);
          const ValueId d = m.in(m.op(boi), 1);
          if (std::find(denoms.begin(), denoms.end(), d) == denoms.end())
            denoms.push_back(d);
        }
      }

      if (denoms.empty() || denoms.size() > 4) {
        m.region(r).ops.push_back(oi);
        continue;
      }

      const ValueId orig_lo = m.in(op, 0);
      const ValueId orig_hi = m.in(op, 1);
      const uint8_t orig_law = op.law;
      const ValueId orig_iv = m.region(body).args[0];
      const vector<OpId> orig_body_ops = m.region(body).ops;

      // Classify constant vs runtime denominators.
      std::unordered_map<uint32_t, double> const_inv;
      vector<ValueId> runtime_denoms;
      for (ValueId d : denoms) {
        const double* cp = const_data(m, I, d);
        if (cp && std::isfinite(cp[0]) && std::fabs(cp[0]) > 1e-150 &&
            std::fabs(cp[0]) < 1e150) {
          const_inv[d.v] = 1.0 / cp[0];
        } else {
          runtime_denoms.push_back(d);
        }
      }

      auto emit_mul_loop =
          [&](const std::unordered_map<uint32_t, ValueId>& inv_map) {
            const size_t before_n = m.region(b.current_region()).ops.size();
            b.for_loop(
                orig_lo, orig_hi, {},
                [&](ValueId new_iv,
                    const std::vector<ValueId>&) -> std::vector<ValueId> {
                  std::unordered_map<uint32_t, ValueId> vmap;
                  vmap[orig_iv.v] = new_iv;
                  for (OpId boi : orig_body_ops) {
                    const Op bop = m.op(boi);
                    if (bop.kind == OpKind::Yield) continue;
                    if (safe_divs.count(boi.v) != 0) {
                      auto it = inv_map.find(m.in(bop, 1).v);
                      if (it != inv_map.end()) {
                        ValueId lx = m.in(bop, 0);
                        if (auto vit = vmap.find(lx.v); vit != vmap.end())
                          lx = vit->second;
                        const ValueId ny =
                            b.binary(BinaryOp::Mul, lx, it->second);
                        vmap[m.out(bop, 0).v] = ny;
                        continue;
                      }
                    }
                    const OpId cloned = clone_op(m, boi, vmap);
                    m.region(b.current_region()).ops.push_back(cloned);
                  }
                  return {};
                });
            const OpId new_loop = m.region(b.current_region()).ops[before_n];
            m.or_op_law(new_loop, orig_law);
          };

      if (runtime_denoms.empty()) {
        std::unordered_map<uint32_t, ValueId> inv_map;
        for (const auto& kv : const_inv)
          inv_map[kv.first] = b.constant(kv.second);
        emit_mul_loop(inv_map);
      } else {
        // The guard and the reciprocals are pure and cannot throw, so they
        // go in the outermost region where every denominator is defined,
        // before the op there that holds the loop: computed once, and owned
        // by a region that ReverseAd lets a fused FwdBwd loop read from. An
        // If arm (an unswitched check, say) would keep the loop unfused.
        RegionId home = r;
        OpId holder = oi;
        auto defined_above = [&](RegionId at) {
          for (ValueId d : runtime_denoms) {
            const RegionId dr = I.region_of(d);
            if (dr.valid() && !I.within(at, dr)) return false;
            if (dr == at) return false;
          }
          return true;
        };
        while (defined_above(home)) {
          const OpId owner = I.region_owner[home.v];
          if (!owner.valid() || m.op(owner).kind != OpKind::If) break;
          holder = owner;
          home = I.op_region[owner.v];
        }
        const size_t guard_from = m.region(home).ops.size();
        b.set_region(home);
        const ValueId c_lo = b.constant(1e-150);
        const ValueId c_hi = b.constant(1e150);
        ValueId all_ok{};
        for (ValueId d : runtime_denoms) {
          const ValueId ad = b.unary(UnaryOp::Fabs, d);
          const ValueId gt = b.cmp(CmpOp::Gt, ad, c_lo);
          const ValueId lt = b.cmp(CmpOp::Lt, ad, c_hi);
          const ValueId ok = b.binary(BinaryOp::And, gt, lt);
          all_ok = all_ok.valid() ? b.binary(BinaryOp::And, all_ok, ok) : ok;
        }
        // Compute inv_d outside the then-arm via Select(all_ok, d, 1.0), which
        // never divides by 0, a subnormal or inf when all_ok is false.
        std::unordered_map<uint32_t, ValueId> inv_map;
        for (const auto& kv : const_inv)
          inv_map[kv.first] = b.constant(kv.second);
        const ValueId c_one = b.constant(1.0);
        for (ValueId d : runtime_denoms) {
          const ValueId d_safe = b.select(all_ok, d, c_one);
          inv_map[d.v] = b.binary(BinaryOp::Div, c_one, d_safe);
        }
        if (home != r) {
          // Move the new ops in front of the If that holds the loop.
          auto& hops = m.region(home).ops;
          const vector<OpId> guard(hops.begin() + (ptrdiff_t)guard_from,
                                   hops.end());
          hops.resize(guard_from);
          const auto at = std::find(hops.begin(), hops.end(), holder);
          hops.insert(at, guard.begin(), guard.end());
          b.set_region(r);
        }
        b.if_else(
            all_ok,
            [&]() -> std::vector<ValueId> {
              emit_mul_loop(inv_map);
              return {};
            },
            [&]() -> std::vector<ValueId> {
              m.region(b.current_region()).ops.push_back(oi);
              return {};
            });
      }
      ++hoisted;
    }
  };

  walk(m.functions[fn_idx].body);
  if (hoisted > 0) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "hoist_loop_inv_div");
  }
  return hoisted;
}

}  // namespace ir
}  // namespace stanli
