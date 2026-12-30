// StanLIR passes: dead code, control folding, loop-carried values that
// nothing reads, and rematerialization of taped values after AD. The rules
// that every pass follows are at the top of stanlir_passes.cpp.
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

// ---------------------------------------------------------------------------
// Dead code, control folding and loop-carried values

bool dce_root(const Op& op) {
  if (op_is_pinned(op)) return true;
  if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) return true;
  if (op.kind == OpKind::For && (op.law & kLoopPushTrip)) return true;
  if (op.kind == OpKind::While && (op.law & kLoopPushTrip)) return true;
  if (op.kind == OpKind::If && (op.law & kIfPushBit)) return true;
  if (op.kind == OpKind::CallKernel &&
      static_cast<KernelCall>(op.sub) != KernelCall::Forward)
    return true;
  return (op_traits(op.kind).traits & (kTraitSideEffect | kTraitMayThrow)) != 0;
}

// How liveness treats a live control op's results.
enum class ResultLiveness : uint8_t {
  // Every operand of its Yields is live. dead_code needs this: dropping
  // the ops that a live op's dead result yields would leave the Yield
  // reading values that no op defines.
  Whole,
  // A live If makes live only the Yield operands of its live results.
  // prune_carried takes this to find a loop's dead carried values when the
  // loop body updates them inside an If, and removes the If's dead results
  // before dead_code runs again.
  PerIfResult,
  // As PerIfResult, and a For or While makes live only the Yield operands
  // of the carried values that its live results or its body need. An
  // analysis only (mark_unread_ops): no pass drops ops by it.
  PerResult,
};

// Live values of the ops in `ops` (pre-order, with nested ops), given
// `live` on entry; marks live_op. `root` says which ops are live whatever
// reads them; `results` how a live control op's results make its Yield
// operands live.
void liveness(const Module& m, const vector<OpId>& ops,
              vector<uint8_t>& live_op, vector<uint8_t>& live_val,
              bool (*root)(const Op&) = dce_root,
              ResultLiveness results = ResultLiveness::Whole) {
  std::function<bool(const Op&)> nested_live = [&](const Op& op) {
    for (int k = 0; k < op.n_regions; ++k)
      for (OpId oi : m.region(op, k).ops)
        if (m.op(oi).kind != OpKind::Yield && live_op[oi.v]) return true;
    return false;
  };
  bool changed = true;
  const auto mark = [&](ValueId v) {
    if (live_val[v.v]) return;
    live_val[v.v] = 1;
    changed = true;
  };
  // The Yield operands of a live control op that results say are live.
  // False when the op takes the Whole form.
  const auto mark_per_result = [&](const Op& op) {
    if (results == ResultLiveness::Whole) return false;
    if (op.kind == OpKind::If) {
      for (int r = 0; r < op.n_regions; ++r) {
        const std::optional<Op> y = yield_of(m, m.region(op, r));
        for (int k = 0; y && k < y->n_in && k < op.n_out; ++k)
          if (live_val[m.out(op, k).v]) mark(m.in(*y, k));
      }
      return true;
    }
    if (results != ResultLiveness::PerResult ||
        (op.law & (kForReverse | kLoopPushTrip)))
      return false;
    if (op.kind == OpKind::For && op.n_regions == 1) {
      const Region& body = m.region(op, 0);
      const std::optional<Op> y = yield_of(m, body);
      const int n = op.n_out;
      if (!y || y->n_in != n || (int)body.args.size() != n + 1 ||
          op.n_in != n + 2)
        return false;
      mark(m.in(op, 0));
      mark(m.in(op, 1));
      for (int k = 0; k < n; ++k)
        if (live_val[m.out(op, k).v] || live_val[body.args[(size_t)k + 1].v]) {
          mark(m.in(*y, k));
          mark(m.in(op, 2 + k));
        }
      return true;
    }
    if (op.kind == OpKind::While && op.n_regions == 2) {
      const Region& before = m.region(op, 0);
      const Region& after = m.region(op, 1);
      const std::optional<Op> yb = yield_of(m, before);
      const std::optional<Op> ya = yield_of(m, after);
      const int nc = op.n_in, nf = op.n_out;
      if (!yb || !ya || (int)before.args.size() != nc || ya->n_in != nc ||
          (int)after.args.size() != nf || yb->n_in != nf + 1)
        return false;
      mark(m.in(*yb, 0));
      for (int j = 0; j < nf; ++j)
        if (live_val[m.out(op, j).v] || live_val[after.args[(size_t)j].v])
          mark(m.in(*yb, j + 1));
      for (int k = 0; k < nc; ++k)
        if (live_val[before.args[(size_t)k].v]) {
          mark(m.in(op, k));
          mark(m.in(*ya, k));
        }
      return true;
    }
    return false;
  };
  while (changed) {
    changed = false;
    for (size_t p = ops.size(); p-- > 0;) {
      const OpId oi = ops[p];
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) continue;
      // A control op taken per result is visited again on each sweep:
      // another of its results may have become live.
      const bool per_result =
          results != ResultLiveness::Whole && is_control(op.kind);
      if (live_op[oi.v] && !per_result) continue;
      bool live = live_op[oi.v] || root(op);
      for (int k = 0; !live && k < op.n_out; ++k)
        live = live_val[m.out(op, k).v] != 0;
      if (!live && is_control(op.kind)) live = nested_live(op);
      if (!live) continue;
      if (per_result && mark_per_result(op)) {
        if (!live_op[oi.v]) {
          live_op[oi.v] = 1;
          changed = true;
          if (op.kind == OpKind::If)
            for (int k = 0; k < op.n_in; ++k) mark(m.in(op, k));
        }
        continue;
      }
      if (live_op[oi.v]) continue;
      live_op[oi.v] = 1;
      changed = true;
      for (int k = 0; k < op.n_in; ++k) live_val[m.in(op, k).v] = 1;
      for (int r = 0; r < op.n_regions; ++r) {
        const std::optional<Op> y = yield_of(m, m.region(op, r));
        for (int k = 0; y && k < y->n_in; ++k) live_val[m.in(*y, k).v] = 1;
      }
    }
  }
}
}  // namespace
namespace pass_detail {
int dead_code(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FnInfo& I = C.info(false);
  vector<uint8_t> live_op(m.num_ops(), 0), live_val(m.types.size(), 0);
  for (ValueId r : m.functions[fn_idx].results) live_val[r.v] = 1;
  liveness(m, I.ops, live_op, live_val);
  vector<uint8_t> drop(m.num_ops(), 0);
  for (OpId oi : I.ops)
    if (m.op(oi).kind != OpKind::Yield && !live_op[oi.v]) drop[oi.v] = 1;
  return C.changed(drop_ops(m, fn_idx, drop));
}
int dead_code(Module& m, uint32_t fn_idx) {
  AnalysisCache C(m, fn_idx);
  return dead_code(m, fn_idx, C);
}
int copy_propagate(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FnInfo& I = C.info(false);
  Remap rm;
  int n = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::Copy || op.n_in != 1 || op.n_out != 1) continue;
    if (!same_shape(m.type(m.in(op, 0)), m.type(m.out(op, 0)))) continue;
    rm.set(m.out(op, 0), rm.get(m.in(op, 0)));
    ++n;
  }
  apply_remap(m, fn_idx, rm);
  return C.changed(n);
}
int copy_propagate(Module& m, uint32_t fn_idx) {
  AnalysisCache C(m, fn_idx);
  return copy_propagate(m, fn_idx, C);
}

// If with a constant condition; For with zero or one trip; While whose
// first condition is constant false.
int fold_control(Module& m, uint32_t fn_idx, AnalysisCache& C, PassStats* st) {
  const FnInfo& I = C.info(false);
  Remap rm;
  int n = 0;
  // Whether `v` is a constant scalar, looking through the renames made so
  // far.
  auto cval = [&](ValueId v, double* x) {
    return const_scalar(m, I, rm.get(v), x);
  };
  std::function<void(RegionId)> region = [&](RegionId r) {
    const vector<OpId> ops = m.region(r).ops;
    vector<OpId> out;
    auto clear_dead = [&](RegionId dead) {
      walk_regions(m, dead, [&](RegionId rr) { m.region(rr).ops.clear(); });
    };
    auto inline_region = [&](RegionId inner) {
      region(inner);
      const std::optional<Op> y = yield_of(m, m.region(inner));
      for (OpId oi : m.region(inner).ops)
        if (m.op(oi).kind != OpKind::Yield) out.push_back(oi);
      m.region(inner).ops.clear();
      return y;
    };
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      double c;
      if (op.kind == OpKind::If && op.n_regions == 2 &&
          !(op.law & kIfPushBit) && cval(m.in(op, 0), &c)) {
        const int take = c != 0.0 ? 0 : 1;
        const std::optional<Op> y = inline_region(op.region_id(take));
        clear_dead(op.region_id(1 - take));
        for (int k = 0; y && k < op.n_out && k < y->n_in; ++k)
          rm.set(m.out(op, k), m.in(*y, k));
        ++n;
        if (st) ++st->branches_folded;
        continue;
      }
      double lo, hi;
      if (op.kind == OpKind::For && !(op.law & (kForReverse | kLoopPushTrip)) &&
          cval(m.in(op, 0), &lo) && cval(m.in(op, 1), &hi)) {
        const double trip = hi - lo + 1;
        const Region& body = m.region(op, 0);
        if (trip <= 0) {
          clear_dead(op.region_id(0));
          for (int k = 0; k < op.n_out; ++k)
            rm.set(m.out(op, k), m.in(op, 2 + k));
          ++n;
          if (st) ++st->branches_folded;
          continue;
        }
        if (trip == 1 && !body.args.empty()) {
          const ValueId iv = body.args[0];
          const double lov = lo;
          out.push_back(const_op_for(m, iv, &lov));
          for (int k = 0; k < op.n_out && (size_t)k + 1 < body.args.size(); ++k)
            rm.set(body.args[(size_t)k + 1], m.in(op, 2 + k));
          const std::optional<Op> y = inline_region(op.region_id(0));
          for (int k = 0; y && k < op.n_out && k < y->n_in; ++k)
            rm.set(m.out(op, k), m.in(*y, k));
          ++n;
          if (st) ++st->branches_folded;
          continue;
        }
      }
      if (op.kind == OpKind::While && op.n_regions == 2 &&
          !(op.law & kLoopPushTrip)) {
        const Region& before = m.region(op, 0);
        const std::optional<Op> yb = yield_of(m, before);
        double cond;
        if (yb && yb->n_in >= 1 && cval(m.in(*yb, 0), &cond) && cond == 0.0) {
          for (int k = 0; k < op.n_in && (size_t)k < before.args.size(); ++k)
            rm.set(before.args[(size_t)k], m.in(op, k));
          const std::optional<Op> y = inline_region(op.region_id(0));
          clear_dead(op.region_id(1));
          for (int j = 0; y && j < op.n_out && j + 1 < y->n_in; ++j)
            rm.set(m.out(op, j), m.in(*y, j + 1));
          ++n;
          if (st) ++st->branches_folded;
          continue;
        }
      }
      for (int k = 0; k < op.n_regions; ++k) region(op.region_id(k));
      out.push_back(oi);
    }
    m.region(r).ops = std::move(out);
  };
  region(m.functions[fn_idx].body);
  apply_remap(m, fn_idx, rm);
  return n;
}
}  // namespace pass_detail
namespace {
// The ops of a region and its nested regions, pre-order.
vector<OpId> subtree_ops(const Module& m, RegionId r) {
  vector<OpId> ops;
  walk_region(m, r, [&](OpId oi, RegionId) { ops.push_back(oi); });
  return ops;
}

// Live values of region `r` (and nested regions) when `seeds` are live.
// One RegionLive serves many calls: it keeps its arrays (one entry per op
// and per value of the module) and zeroes only the entries that its last
// call set, so a pass that asks once per loop does not clear the whole
// module for each loop. A result holds until the next call.
class RegionLive {
 public:
  const vector<uint8_t>& operator()(const Module& m, RegionId r,
                                    const vector<ValueId>& seeds) {
    for (OpId oi : ops_) live_op_[oi.v] = 0;
    for (ValueId v : set_) live_val_[v.v] = 0;
    if (live_op_.size() < m.num_ops()) live_op_.resize(m.num_ops(), 0);
    if (live_val_.size() < m.types.size()) live_val_.resize(m.types.size(), 0);
    ops_ = subtree_ops(m, r);
    for (ValueId v : seeds) live_val_[v.v] = 1;
    liveness(m, ops_, live_op_, live_val_, dce_root,
             ResultLiveness::PerIfResult);
    // liveness sets live_val only for the inputs of these ops (a Yield's
    // among them), so these and the seeds are what the next call zeroes.
    set_ = seeds;
    for (OpId oi : ops_) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) set_.push_back(m.in(op, k));
    }
    return live_val_;
  }

 private:
  vector<uint8_t> live_op_, live_val_;
  vector<OpId> ops_;
  vector<ValueId> set_;
};

template <typename T>
vector<T> keep_mask(const vector<T>& v, const vector<uint8_t>& keep,
                    size_t first = 0) {
  vector<T> out(v.begin(), v.begin() + (std::ptrdiff_t)first);
  for (size_t k = first; k < v.size(); ++k)
    if (keep[k - first]) out.push_back(v[k]);
  return out;
}

// Drops the results of the Ifs in `ops` (a loop body's subtree) that `live`
// says nothing live reads. A dropped carried value may still be a Yield
// operand of such an If, at any depth; this removes those reads at once,
// so no If yields a region argument that the loop no longer has. Ops that
// read a dropped result are dead, and dead_code removes them next.
int drop_dead_if_results(Module& m, const vector<OpId>& ops,
                         const vector<uint8_t>& live) {
  int dropped = 0;
  for (OpId oi : ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::If || op.n_regions != 2 || op.n_out == 0) continue;
    const RegionId rt = op.region_id(0), re = op.region_id(1);
    if (m.region(rt).ops.empty() || m.region(re).ops.empty()) continue;
    const OpId yt = m.region(rt).ops.back(), ye = m.region(re).ops.back();
    const Op ytop = m.op(yt), yeop = m.op(ye);
    const size_t n = op.n_out;
    if (ytop.kind != OpKind::Yield || yeop.kind != OpKind::Yield ||
        ytop.n_in != n || yeop.n_in != n)
      continue;
    vector<uint8_t> need(n, 0);
    for (size_t k = 0; k < n; ++k) need[k] = live[m.out(op, (int)k).v];
    const int dead = (int)std::count(need.begin(), need.end(), 0);
    if (dead == 0) continue;
    set_outs(m, oi, keep_mask(outs_of(m, op), need));
    set_ins(m, yt, keep_mask(ins_of(m, ytop), need));
    set_ins(m, ye, keep_mask(ins_of(m, yeop), need));
    dropped += dead;
  }
  return dropped;
}

int prune_carried(Module& m, uint32_t fn_idx, AnalysisCache& C) {
  const FnInfo& I = C.info(false);
  int pruned = 0;
  RegionLive region_live, region_live_b;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && !(op.law & kForReverse)) {
      const RegionId rb = op.region_id(0);
      const OpId yi =
          m.region(rb).ops.empty() ? OpId{} : m.region(rb).ops.back();
      if (!yi.valid() || m.op(yi).kind != OpKind::Yield) continue;
      const size_t n = op.n_out;
      if (m.region(rb).args.size() != n + 1 || m.op(yi).n_in != n) continue;
      vector<uint8_t> need(n, 0);
      for (size_t k = 0; k < n; ++k) need[k] = I.n_uses(m.out(op, (int)k)) > 0;
      const vector<uint8_t>* live = nullptr;
      for (bool changed = true; changed;) {
        changed = false;
        vector<ValueId> seeds;
        const Op yop = m.op(yi);
        for (size_t k = 0; k < n; ++k)
          if (need[k]) seeds.push_back(m.in(yop, (int)k));
        live = &region_live(m, rb, seeds);
        for (size_t k = 0; k < n; ++k)
          if (!need[k] && (*live)[m.region(rb).args[k + 1].v]) {
            need[k] = 1;
            changed = true;
          }
      }
      const int dead = (int)std::count(need.begin(), need.end(), 0);
      if (dead == 0) continue;
      set_ins(m, oi, keep_mask(ins_of(m, op), need, 2));
      set_outs(m, oi, keep_mask(outs_of(m, op), need));
      m.region(rb).args = keep_mask(m.region(rb).args, need, 1);
      set_ins(m, yi, keep_mask(ins_of(m, m.op(yi)), need));
      pruned += dead + drop_dead_if_results(m, subtree_ops(m, rb), *live);
    } else if (op.kind == OpKind::While && op.n_regions == 2) {
      const RegionId rb = op.region_id(0), ra = op.region_id(1);
      if (m.region(rb).ops.empty() || m.region(ra).ops.empty()) continue;
      const OpId yb = m.region(rb).ops.back(), ya = m.region(ra).ops.back();
      const Op ybop = m.op(yb), yaop = m.op(ya);
      if (ybop.kind != OpKind::Yield || yaop.kind != OpKind::Yield) continue;
      const size_t nc = op.n_in, nf = op.n_out;
      if (m.region(rb).args.size() != nc || yaop.n_in != nc ||
          m.region(ra).args.size() != nf || ybop.n_in != nf + 1)
        continue;
      vector<uint8_t> need_c(nc, 0), need_f(nf, 0);
      for (size_t j = 0; j < nf; ++j)
        need_f[j] = I.n_uses(m.out(op, (int)j)) > 0;
      const vector<uint8_t>*lb_last = nullptr, *la_last = nullptr;
      for (bool changed = true; changed;) {
        changed = false;
        vector<ValueId> sb{m.in(ybop, 0)}, sa;
        for (size_t j = 0; j < nf; ++j)
          if (need_f[j]) sb.push_back(m.in(ybop, (int)j + 1));
        for (size_t k = 0; k < nc; ++k)
          if (need_c[k]) sa.push_back(m.in(yaop, (int)k));
        lb_last = &region_live_b(m, rb, sb);
        la_last = &region_live(m, ra, sa);
        const vector<uint8_t>& lb = *lb_last;
        const vector<uint8_t>& la = *la_last;
        for (size_t j = 0; j < nf; ++j)
          if (!need_f[j] && la[m.region(ra).args[j].v]) {
            need_f[j] = 1;
            changed = true;
          }
        for (size_t k = 0; k < nc; ++k)
          if (!need_c[k] && lb[m.region(rb).args[k].v]) {
            need_c[k] = 1;
            changed = true;
          }
      }
      const int dead = (int)std::count(need_c.begin(), need_c.end(), 0) +
                       (int)std::count(need_f.begin(), need_f.end(), 0);
      if (dead == 0) continue;
      set_ins(m, oi, keep_mask(ins_of(m, op), need_c));
      set_outs(m, oi, keep_mask(outs_of(m, op), need_f));
      m.region(rb).args = keep_mask(m.region(rb).args, need_c);
      m.region(ra).args = keep_mask(m.region(ra).args, need_f);
      set_ins(m, yb, keep_mask(ins_of(m, ybop), need_f, 1));
      set_ins(m, ya, keep_mask(ins_of(m, yaop), need_c));
      pruned += dead;
      pruned += drop_dead_if_results(m, subtree_ops(m, rb), *lb_last);
      pruned += drop_dead_if_results(m, subtree_ops(m, ra), *la_last);
    } else if (op.kind == OpKind::If && op.n_regions == 2 && op.n_out > 0) {
      const RegionId rt = op.region_id(0), re = op.region_id(1);
      if (m.region(rt).ops.empty() || m.region(re).ops.empty()) continue;
      const OpId yt = m.region(rt).ops.back(), ye = m.region(re).ops.back();
      const Op ytop = m.op(yt), yeop = m.op(ye);
      if (ytop.kind != OpKind::Yield || yeop.kind != OpKind::Yield) continue;
      const size_t n = op.n_out;
      if (ytop.n_in != n || yeop.n_in != n) continue;
      vector<uint8_t> need(n, 0);
      for (size_t k = 0; k < n; ++k) need[k] = I.n_uses(m.out(op, (int)k)) > 0;
      const int dead = (int)std::count(need.begin(), need.end(), 0);
      if (dead == 0) continue;
      set_outs(m, oi, keep_mask(outs_of(m, op), need));
      set_ins(m, yt, keep_mask(ins_of(m, ytop), need));
      set_ins(m, ye, keep_mask(ins_of(m, yeop), need));
      pruned += dead;
    }
  }
  return pruned;
}
}  // namespace

int64_t compact_pool(Module& m) {
  vector<uint8_t> reached(m.num_ops(), 0);
  for (const Function& f : m.functions)
    if (f.body.valid())
      walk_regions(m, f.body, [&](RegionId r) {
        for (OpId oi : m.region(r).ops) reached[oi.v] = 1;
      });
  vector<double> pool;
  std::map<std::pair<uint32_t, int64_t>, uint32_t> moved;
  int64_t dead_len = 0;
  for (size_t oi = 0; oi < m.num_ops(); ++oi) {
    const Op op = m.op(OpId{(uint32_t)oi});
    if (op.kind != OpKind::Const || op.n_out != 1) continue;
    const int64_t n = m.type(m.out(op)).size();
    if (!reached[oi]) {
      dead_len = std::max(dead_len, n);
      continue;
    }
    if ((int64_t)op.aux + n > (int64_t)m.pool.size()) return 0;
    const auto key = std::make_pair(op.aux, n);
    if (moved.count(key)) continue;
    moved[key] = (uint32_t)pool.size();
    pool.insert(pool.end(), m.pool.begin() + op.aux,
                m.pool.begin() + op.aux + n);
  }
  const int64_t zeros_at = (int64_t)pool.size();
  if ((int64_t)m.pool.size() <= zeros_at + dead_len) return 0;
  pool.resize((size_t)(zeros_at + dead_len), 0.0);
  for (size_t oi = 0; oi < m.num_ops(); ++oi) {
    const OpId id{(uint32_t)oi};
    const Op op = m.op(id);
    if (op.kind != OpKind::Const || op.n_out != 1) continue;
    m.set_op_aux(id, reached[oi] ? moved.at({op.aux, m.type(m.out(op)).size()})
                                 : (uint32_t)zeros_at);
  }
  const int64_t removed = (int64_t)m.pool.size() - (int64_t)pool.size();
  m.pool = std::move(pool);
  m.pool.shrink_to_fit();
  return removed;
}

namespace pass_detail {
int dce_and_cleanup(Module& m, uint32_t fn_idx, AnalysisCache& C,
                    PassStats* stats) {
  if (has_dyn_types(m, fn_idx)) return 0;
  int total = 0;
  for (int round = 0; round < 8; ++round) {
    int changed = C.changed(fold_control(m, fn_idx, C, stats));
    const int pruned = C.changed(prune_carried(m, fn_idx, C));
    if (stats) stats->carried_pruned += pruned;
    changed += pruned;
    changed += copy_propagate(m, fn_idx, C);
    const int removed = dead_code(m, fn_idx, C);
    if (stats) stats->ops_removed += removed;
    changed += removed;
    total += changed;
    if (!changed) break;
  }
  return total;
}
}  // namespace pass_detail

void pass_dce_and_cleanup(Module& m, uint32_t fn_idx, PassStats* stats) {
  if (has_dyn_types(m, fn_idx)) return;
  // One set of analyses serves each pass until one changes the IR.
  AnalysisCache C(m, fn_idx);
  dce_and_cleanup(m, fn_idx, C, stats);
}
namespace pass_detail {
// An op computed by a Stan Math function that may reject its arguments
// (stanlir_interp.cpp: unary_value, binary_value, special_value). Every
// table row is one. A kernel call that may throw has kMayThrow already.
bool calls_checked_math(const Op& op) {
  switch (op.kind) {
    case OpKind::Unary:
      switch ((UnaryOp)op.sub) {
        case UnaryOp::Log1p:
          return op.aux == kLog1pChecked;
        case UnaryOp::Log1m:
        case UnaryOp::Lgamma:
        case UnaryOp::Digamma:
        case UnaryOp::Log1pExp:
        case UnaryOp::InvLogit:
        case UnaryOp::Logit:
        case UnaryOp::Phi:
        case UnaryOp::InvPhi:
        case UnaryOp::Table:
          return true;
        default:
          return false;
      }
    case OpKind::Binary:
      switch ((BinaryOp)op.sub) {
        case BinaryOp::LogSumExp:
        case BinaryOp::LogDiffExp:
        case BinaryOp::MultiplyLog:
        case BinaryOp::Lbeta:
          return true;
        default:
          return false;
      }
    case OpKind::Ternary:
      return (TernaryOp)op.sub == TernaryOp::LogMix;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Extract:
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
    case OpKind::Count_:
      return false;
  }
  return false;
}
}  // namespace pass_detail
namespace {
// An op whose pullback multiplies the adjoint by a partial that depends on
// the operands' values, and so may be infinite or NaN: a scalar rule that
// reads a primal value (unary_reads and so on, from stanlir_ops.hpp).
// Additions, subtractions, negation, rounding, comparisons and the ops that
// only move elements pass the adjoint on unchanged (or drop it).
bool value_dependent_pullback(const Module& m, const Op& op) {
  switch (op.kind) {
    // An opcode at or past Count_ is malformed; keep the conservative answer.
    case OpKind::Unary:
      return op.sub >= static_cast<uint32_t>(UnaryOp::Count_) ||
             unary_reads((UnaryOp)op.sub) != 0;
    case OpKind::Binary:
      return op.sub >= static_cast<uint32_t>(BinaryOp::Count_) ||
             binary_reads((BinaryOp)op.sub) != 0;
    case OpKind::Ternary:
      return ternary_reads((TernaryOp)op.sub) != 0;
    case OpKind::Reduce:
      return reduce_reads((ReduceOp)op.sub) != 0;
    case OpKind::CallKernel:
      return (KernelCall)op.sub == KernelCall::Forward &&
             m.sites[op.aux].backward != nullptr;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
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
    case OpKind::Count_:
      return false;
  }
  return false;
}

// An op that changes what the program returns or does: the roots of the
// values that the model reads. A check (kMayThrow, CheckIndex) is not one:
// the ops whose values only a check reads are still unread, and a loop
// that holds only checks does not make the values that it carries read.
bool value_root(const Op& op) {
  if (op.kind == OpKind::CheckIndex) return false;
  if (op.flags & kEffect) return true;
  return op_has_trait(op.kind, kTraitSideEffect);
}
}  // namespace

int mark_unread_ops(Module& m, uint32_t fn_idx, bool forward_only,
                    const GradValues* grad) {
  const FnInfo I = analyze(m, fn_idx);
  vector<uint8_t> live_op(m.num_ops(), 0), live_val(m.types.size(), 0);
  for (ValueId r : m.functions[fn_idx].results) live_val[r.v] = 1;
  // Per result, as prune_carried finds a loop's dead carried values: a
  // checked op that only a dead carried value or If result reads is unread,
  // and its pin keeps prune_carried from removing it.
  liveness(m, I.ops, live_op, live_val, value_root, ResultLiveness::PerResult);
  // The ops that only @grad partials need: live from the partials, and not
  // live from the roots and the @grad values, each loop-carried value and
  // If result taken on its own (a partial accumulated in vg's loop is
  // carried beside its value). Such an op is a derivative that nothing
  // reads: it is not pinned, and its domain check does not pin it either,
  // so the passes remove it.
  vector<uint8_t> partial_only;
  if (grad != nullptr) {
    for (const vector<ValueId>* vs : {&grad->values, &grad->partials})
      for (ValueId v : *vs)
        if (v.v >= m.types.size())
          throw std::logic_error(
              "mark_unread_ops: a @grad value is not in the module");
    for (const auto& [first, end] : grad->bodies)
      if (first > end || end > m.num_ops())
        throw std::logic_error(
            "mark_unread_ops: a @grad body is not in the module");
  }
  if (grad != nullptr && !grad->partials.empty()) {
    vector<uint8_t> partial_op(m.num_ops(), 0), partial_val(m.types.size(), 0);
    for (ValueId v : grad->partials) partial_val[v.v] = 1;
    liveness(
        m, I.ops, partial_op, partial_val, [](const Op&) { return false; },
        ResultLiveness::PerResult);
    // A @grad value that no partial reads is needed even when nothing reads
    // it, as a call's value is; one that a partial reads (a call inside
    // another vg's partial) is needed only if the roots read it.
    vector<uint8_t> keep_op(m.num_ops(), 0), keep_val(m.types.size(), 0);
    for (ValueId r : m.functions[fn_idx].results) keep_val[r.v] = 1;
    for (ValueId v : grad->values)
      if (!partial_val[v.v]) keep_val[v.v] = 1;
    liveness(m, I.ops, keep_op, keep_val, value_root,
             ResultLiveness::PerResult);
    vector<uint8_t> in_body(m.num_ops(), 0);
    for (const auto& [first, end] : grad->bodies)
      std::fill(in_body.begin() + first, in_body.begin() + end, 1);
    partial_only.assign(m.num_ops(), 0);
    for (OpId oi : I.ops) {
      const Op op = m.op(oi);
      if (!in_body[oi.v] || !partial_op[oi.v] || keep_op[oi.v] ||
          is_control(op.kind) || op.kind == OpKind::Yield ||
          (op.flags & kEffect))
        continue;
      partial_only[oi.v] = 1;
      if (op.flags & kMayThrow) m.clear_op_flags(oi, kMayThrow);
    }
  }
  int marked = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (live_op[oi.v] || op.kind == OpKind::Yield || is_control(op.kind))
      continue;
    if (!partial_only.empty() && partial_only[oi.v]) continue;
    bool var = false;
    for (int k = 0; k < op.n_out; ++k)
      var = var || m.type(m.out(op, k)).has(kStaticVar);
    const bool keep = calls_checked_math(op) ||
                      (!forward_only && var && value_dependent_pullback(m, op));
    if (!keep) continue;
    m.or_op_flags(oi, (uint8_t)(kMayThrow | kKeepUnread));
    ++marked;
  }
  return marked;
}

}  // namespace ir
}  // namespace stanli
