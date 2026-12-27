// Linear-scan register allocation (see regalloc.hpp).
#include "regalloc.hpp"

#include <algorithm>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <queue>

#include "a64_enc.hpp"

namespace veclift {

// Frames stay far below 2^31 bytes, so that the emitters' sums of frame,
// outgoing area and saves cannot overflow int32_t.
constexpr int64_t kMaxFrame = int64_t(1) << 30;

int value_bytes(Type t, const RegInfo& ri) {
  return is_vector(t) ? ri.vbytes : 8;
}

bool imm_b(const Function& fn, const Inst& in, const RegInfo& ri, int64_t* v) {
  switch (in.op) {
    case Op::Add:
    case Op::Sub:
    case Op::Cmp:
    case Op::Shl:
    case Op::Lshr:
    case Op::Ashr:
      break;
    default:
      return false;
  }
  if (in.a == kNone || in.b == kNone || in.b >= fn.insts.size()) return false;
  const Op cop = fn.insts[in.b].op;
  if (cop != Op::ConstI32 && cop != Op::ConstI64) return false;
  const Type t = in.op == Op::Cmp ? fn.insts[in.a].type : in.type;
  if (t != Type::I32 && t != Type::I64) return false;
  const uint64_t bits = fn.const_bits(in.b);
  const int64_t x =
      t == Type::I32 ? (int64_t)(int32_t)(uint32_t)bits : (int64_t)bits;
  bool ok;
  if (in.op == Op::Shl || in.op == Op::Lshr || in.op == Op::Ashr)
    ok = x >= 0 && x < (t == Type::I64 ? 64 : 32);
  else if (ri.a64)
    ok = x > -4096 && x < 4096;
  else
    ok = x >= INT32_MIN && x <= INT32_MAX;
  if (ok && v) *v = x;
  return ok;
}

bool addr_fold(const Function& fn, const Inst& in, const RegInfo& ri) {
  return !ri.a64 && in.op == Op::Add && in.type == Type::I64 &&
         in.a < fn.insts.size() && fn.insts[in.a].op != Op::Add &&
         imm_b(fn, in, ri);
}

Remat remat_inst(const Function& fn, const Inst& in, const RegInfo& ri) {
  switch (in.op) {
    case Op::ConstI32:
    case Op::ConstI64:
    case Op::ConstF64:
      return Remat::Const;
    case Op::Alloca:
      return Remat::Alloca;
    case Op::Vsplat: {
      // x86-64 loads any splat from a literal. AArch64 builds only the
      // constants that one instruction gives (movi, fmov): two (the scalar,
      // then dup) would cost more than a reload from the slot.
      if (in.a >= fn.insts.size() || !fn.is_const(in.a)) return Remat::None;
      const uint64_t bits = fn.const_bits(in.a);
      uint32_t imm8;
      return !ri.a64 || bits == 0 || a64::fp_imm8(bits, &imm8) ? Remat::Splat
                                                               : Remat::None;
    }
    case Op::Add:
      return is_int_scalar(in.type) && imm_b(fn, in, ri) ? Remat::Add
                                                         : Remat::None;
    default:
      return Remat::None;
  }
}

bool can_fuse_cmp(const Function& fn, const Inst& user, uint32_t cmp,
                  const RegInfo& ri) {
  if (cmp >= fn.insts.size() || user.a != cmp) return false;
  const Inst& c = fn.insts[cmp];
  if (c.op != Op::Cmp) return false;
  const Type st = fn.insts[c.a].type;
  if (st != Type::I32 && st != Type::I64 && st != Type::F64) return false;
  if (user.op == Op::BrCond || user.op == Op::TrapIf) return true;
  if (user.op != Op::Select) return false;
  if (ri.a64 || st != Type::F64 || !is_int_scalar(user.type)) return true;
  const Cond k = (Cond)c.aux;
  return k != Cond::Eq && k != Cond::Ne;
}

namespace {

// Stable sort of `ids` by signed `start[id]` via a single uint64_t sort,
// avoiding separate std::stable_sort / inplace_merge instantiations.
void sort_by_start(std::vector<uint32_t>& ids,
                   const std::vector<int32_t>& start) {
  const size_t n = ids.size();
  if (n < 2) return;
  std::vector<uint64_t> keys;
  keys.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t s = static_cast<uint32_t>(start[ids[i]]) ^ 0x80000000u;
    keys.push_back((s << 32) | static_cast<uint32_t>(i));
  }
  std::sort(keys.begin(), keys.end());
  std::vector<uint32_t> sorted;
  sorted.reserve(n);
  for (uint64_t k : keys) sorted.push_back(ids[static_cast<uint32_t>(k)]);
  ids.swap(sorted);
}

std::vector<int32_t>& slot_bucket(
    std::vector<std::pair<int, std::vector<int32_t>>>& buckets, int bytes) {
  for (auto& kv : buckets)
    if (kv.first == bytes) return kv.second;
  buckets.emplace_back(bytes, std::vector<int32_t>{});
  return buckets.back().second;
}

bool verify_fail(std::string* err, const char* fmt, ...) {
  if (err) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    *err = std::string("regalloc verify: ") + buf;
  }
  return false;
}

}  // namespace

std::vector<uint8_t> pick_intervals(const std::vector<int32_t>& start,
                                    const std::vector<int32_t>& end,
                                    const std::vector<double>& w, int k) {
  const size_t n = start.size();
  std::vector<uint8_t> picked(n, 0);
  if (k <= 0) return picked;
  // The intervals that may be picked, by start. Intervals that overlap no
  // other one in a group (a connected component of the overlap graph)
  // never constrain each other, so each group is solved on its own: a
  // sweep in start order begins a new group at the first interval that
  // starts at or after every earlier interval ends. The callers pass
  // intervals sorted by start; other input is sorted here.
  std::vector<uint32_t> idx;
  for (size_t i = 0; i < n; ++i)
    if (start[i] < end[i] && w[i] > 0) idx.push_back((uint32_t)i);
  auto by_start = [&](uint32_t a, uint32_t b) { return start[a] < start[b]; };
  if (!std::is_sorted(idx.begin(), idx.end(), by_start))
    sort_by_start(idx, start);

  // Within a group, nodes are the distinct endpoints in order. A chain
  // edge of capacity k and cost 0 joins each node to the next; each
  // interval is an edge of capacity 1 and cost -w from its start to its
  // end. A flow of k units from the first node to the last is a set of
  // intervals with at most k over any point, and a cheapest one has the
  // largest total benefit. The buffers below are reused by every group.
  struct E {
    int to, cap;
    double cost;
    uint32_t item;  // interval index, or kNone for a chain edge
  };
  std::vector<int32_t> xs;
  std::vector<E> es;            // edge 2i and its residual 2i + 1
  std::vector<int> first, adj;  // out-edges of node a: adj[first[a]..]
  std::vector<double> pot, dist;
  std::vector<int> via;
  using QE = std::pair<double, int>;
  std::vector<QE> qbuf;
  auto solve = [&](const uint32_t* g, size_t ng) {
    if (ng <= (size_t)k) {  // never more than k over any point
      for (size_t j = 0; j < ng; ++j) picked[g[j]] = 1;
      return;
    }
    xs.clear();
    for (size_t j = 0; j < ng; ++j) {
      xs.push_back(start[g[j]]);
      xs.push_back(end[g[j]]);
    }
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    const int m = (int)xs.size();
    auto node = [&](int32_t x) {
      return (int)(std::lower_bound(xs.begin(), xs.end(), x) - xs.begin());
    };
    es.clear();
    auto add = [&](int a, int b, int cap, double cost, uint32_t item) {
      es.push_back({b, cap, cost, item});
      es.push_back({a, 0, -cost, item});
    };
    for (int i = 0; i + 1 < m; ++i) add(i, i + 1, k, 0.0, kNone);
    for (size_t j = 0; j < ng; ++j)
      add(node(start[g[j]]), node(end[g[j]]), 1, -w[g[j]], g[j]);
    // Flat adjacency, each node's edges in the order that they were added.
    // Edge ei leaves the node that its partner ei ^ 1 enters.
    first.assign((size_t)m + 1, 0);
    for (size_t ei = 0; ei < es.size(); ++ei)
      ++first[(size_t)es[ei ^ 1u].to + 1];
    for (int a = 0; a < m; ++a) first[(size_t)a + 1] += first[(size_t)a];
    adj.resize(es.size());
    via.assign(first.begin(), first.end() - 1);  // fill cursor
    for (size_t ei = 0; ei < es.size(); ++ei)
      adj[(size_t)via[(size_t)es[ei ^ 1u].to]++] = (int)ei;
    // Potentials: shortest distances in the first graph, a DAG whose edges
    // all go forward, so that every reduced cost is nonnegative.
    const double inf = 1e300;
    pot.assign((size_t)m, inf);
    dist.resize((size_t)m);
    pot[0] = 0;
    for (int a = 0; a < m; ++a)
      for (int p = first[(size_t)a]; p < first[(size_t)a + 1]; ++p) {
        const E& e = es[(size_t)adj[(size_t)p]];
        if (e.cap > 0 && pot[(size_t)a] + e.cost < pot[(size_t)e.to])
          pot[(size_t)e.to] = pot[(size_t)a] + e.cost;
      }
    for (int sent = 0; sent < k;) {
      std::fill(dist.begin(), dist.end(), inf);
      std::fill(via.begin(), via.end(), -1);
      // A binary heap on a reused buffer, smallest distance first.
      std::vector<QE>& q = qbuf;
      q.clear();
      dist[0] = 0;
      q.push_back({0.0, 0});
      while (!q.empty()) {
        std::pop_heap(q.begin(), q.end(), std::greater<QE>());
        const QE t = q.back();
        q.pop_back();
        const int a = t.second;
        if (t.first > dist[(size_t)a]) continue;
        for (int p = first[(size_t)a]; p < first[(size_t)a + 1]; ++p) {
          const int ei = adj[(size_t)p];
          const E& e = es[(size_t)ei];
          if (e.cap <= 0) continue;
          // Rounding can leave a reduced cost a hair below zero.
          const double rc =
              std::max(0.0, e.cost + pot[(size_t)a] - pot[(size_t)e.to]);
          if (dist[(size_t)a] + rc < dist[(size_t)e.to]) {
            dist[(size_t)e.to] = dist[(size_t)a] + rc;
            via[(size_t)e.to] = ei;
            q.push_back({dist[(size_t)e.to], e.to});
            std::push_heap(q.begin(), q.end(), std::greater<QE>());
          }
        }
      }
      if (dist[(size_t)m - 1] >= inf) break;
      for (int a = 0; a < m; ++a)
        if (dist[(size_t)a] < inf) pot[(size_t)a] += dist[(size_t)a];
      int f = k - sent;
      for (int a = m - 1; a != 0; a = es[(size_t)via[(size_t)a] ^ 1u].to)
        f = std::min(f, es[(size_t)via[(size_t)a]].cap);
      for (int a = m - 1; a != 0; a = es[(size_t)via[(size_t)a] ^ 1u].to) {
        es[(size_t)via[(size_t)a]].cap -= f;
        es[(size_t)via[(size_t)a] ^ 1u].cap += f;
      }
      sent += f;
    }
    for (size_t ei = 0; ei < es.size(); ei += 2)
      if (es[ei].item != kNone && es[ei].cap == 0) picked[es[ei].item] = 1;
  };
  for (size_t a = 0; a < idx.size();) {
    size_t b = a + 1;
    int32_t max_end = end[idx[a]];
    for (; b < idx.size() && start[idx[b]] < max_end; ++b)
      max_end = std::max(max_end, end[idx[b]]);
    solve(idx.data() + a, b - a);
    a = b;
  }
  return picked;
}

namespace {

#if defined(_MSC_VER)
#define VECLIFT_REGALLOC_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define VECLIFT_REGALLOC_NOINLINE __attribute__((noinline))
#else
#define VECLIFT_REGALLOC_NOINLINE
#endif

VECLIFT_REGALLOC_NOINLINE void compute_block_order(
    const Function& fn, const std::vector<uint32_t>& rpo_order,
    const std::vector<uint32_t>& idom,
    const std::vector<std::vector<uint32_t>>& preds, std::vector<uint8_t>& cold,
    std::vector<uint32_t>& order, std::vector<uint32_t>& out_order) {
  const size_t nb = fn.blocks.size();
  cold.assign(nb, 0);
  {
    std::vector<uint8_t> seen(nb, 0);
    for (uint32_t b : rpo_order) {
      seen[b] = 1;
      if (b == 0) continue;
      bool all_cold = !preds[b].empty();
      for (uint32_t p : preds[b]) all_cold &= seen[p] && cold[p];
      cold[b] = fn.blocks[b].cold || all_cold;
    }
  }
  order.clear();
  {
    std::vector<std::vector<uint32_t>> owned(nb);
    for (uint32_t b : rpo_order) {
      if (!cold[b]) continue;
      uint32_t h = idom[b];
      while (h != kNone && cold[h] && idom[h] != h) h = idom[h];
      owned[h == kNone ? 0 : h].push_back(b);
    }
    for (uint32_t b : rpo_order) {
      if (cold[b]) continue;
      order.push_back(b);
      for (uint32_t c : owned[b]) order.push_back(c);
    }
    for (uint32_t b : rpo_order)  // emission: hot blocks, then cold ones
      if (!cold[b]) out_order.push_back(b);
    for (uint32_t b : order)
      if (cold[b]) out_order.push_back(b);
  }
}

VECLIFT_REGALLOC_NOINLINE void compute_loop_depths(
    const Function& fn, const std::vector<uint32_t>& rpo_order,
    const std::vector<uint32_t>& idom, const std::vector<uint32_t>& order,
    const std::vector<std::vector<uint32_t>>& preds,
    const std::vector<uint8_t>& cold, std::vector<int>& depth,
    std::vector<uint8_t>& loop_head) {
  const size_t nb = fn.blocks.size();
  depth.assign(nb, 0);
  loop_head.assign(nb, 0);
  const DomOrder dom = dom_order(idom, rpo_order);
  std::vector<uint32_t> stack;
  std::vector<uint32_t> mark(nb, kNone);
  uint32_t loop_id = 0;
  for (uint32_t u : order) {
    Function::Edge e[2];
    const int ns = fn.succs(fn.insts[fn.blocks[u].insts.back()], e);
    for (int k = 0; k < ns; ++k) {
      const uint32_t h = e[k].block;
      if (!dom.dominates(h, u)) continue;
      ++loop_id;
      mark[h] = loop_id;
      ++depth[h];
      loop_head[h] = !cold[h];
      stack.assign(1, u);
      while (!stack.empty()) {
        const uint32_t x = stack.back();
        stack.pop_back();
        if (mark[x] == loop_id) continue;
        mark[x] = loop_id;
        ++depth[x];
        for (uint32_t p : preds[x])
          if (idom[p] != kNone) stack.push_back(p);
      }
    }
  }
}

VECLIFT_REGALLOC_NOINLINE std::vector<uint8_t> compute_kept_set(
    const Function& fn, const RegInfo& ri, const std::vector<uint32_t>& ivs,
    const std::vector<int32_t>& start, const std::vector<int32_t>& end,
    const std::vector<double>& weight, const std::vector<uint8_t>& to_slot,
    const std::vector<int8_t>& pre, const std::vector<int32_t>& call_pos,
    const std::vector<double>& call_freq,
    const std::vector<uint32_t>& def_block, const std::vector<double>& freq,
    const std::vector<uint8_t>& is_remat, bool stress) {
  const size_t nv = fn.insts.size();
  std::vector<uint8_t> keep(nv, 1);
  auto crosses = [&](uint32_t v) {
    auto it = std::upper_bound(call_pos.begin(), call_pos.end(), start[v]);
    return it != call_pos.end() && *it < end[v];
  };
  auto saves_cost = [&](uint32_t v) {
    const size_t a =
        (size_t)(std::upper_bound(call_pos.begin(), call_pos.end(), start[v]) -
                 call_pos.begin());
    const size_t z =
        (size_t)(std::lower_bound(call_pos.begin(), call_pos.end(), end[v]) -
                 call_pos.begin());
    const double c = z > a ? call_freq[z] - call_freq[a] : 0.0;
    return c + std::min(c, freq[def_block[v]]);
  };
  for (int cls = 0; cls < 2; ++cls) {
    const int k = ri.norder[cls];
    std::vector<uint32_t> vs;
    std::vector<uint64_t> ev;
    auto pack_ev = [](int32_t pos, uint32_t tag) {
      const uint64_t p = static_cast<uint32_t>(pos) ^ 0x80000000u;
      return (p << 32) | tag;
    };
    auto ev_pos = [](uint64_t e) {
      return static_cast<int32_t>(static_cast<uint32_t>(e >> 32) ^ 0x80000000u);
    };
    for (uint32_t v : ivs) {
      if (reg_class(fn.insts[v].type) != cls || is_remat[v] || to_slot[v])
        continue;
      vs.push_back(v);
      ev.push_back(pack_ev(start[v], 1u));
      ev.push_back(pack_ev(end[v], 0u));
    }
    std::sort(ev.begin(), ev.end());  // at equal positions, ends first
    std::vector<int32_t> over;        // pairs: from, to
    int live = 0;
    for (size_t i = 0; i < ev.size(); ++i) {
      live += (ev[i] & 1u) ? 1 : -1;
      const int32_t p0 = ev_pos(ev[i]);
      if (live > k && i + 1 < ev.size()) {
        const int32_t p1 = ev_pos(ev[i + 1]);
        if (p1 > p0) {
          if (!over.empty() && over.back() == p0)
            over.back() = p1;
          else {
            over.push_back(p0);
            over.push_back(p1);
          }
        }
      }
    }
    if (over.empty()) continue;
    auto competes = [&](uint32_t v) {  // [start, end) meets a range of over
      auto it = std::upper_bound(over.begin(), over.end(), start[v]);
      const size_t i = (size_t)(it - over.begin());
      if (i % 2) return true;  // start lies inside a range
      return i < over.size() && over[i] < end[v];
    };
    std::vector<uint32_t> cand;
    std::vector<int32_t> cs, ce;
    std::vector<double> cw;
    for (uint32_t v : vs)
      if (competes(v)) {
        cand.push_back(v);
        cs.push_back(start[v]);
        ce.push_back(end[v]);
        cw.push_back(!stress && pre[v] < 0 && crosses(v)
                         ? weight[v] - saves_cost(v)
                         : weight[v]);
      }
    const std::vector<uint8_t> pick = pick_intervals(cs, ce, cw, k);
    for (size_t j = 0; j < cand.size(); ++j) keep[cand[j]] = pick[j];
  }
  return keep;
}

template <typename RndFn>
VECLIFT_REGALLOC_NOINLINE bool layout_frame_slots(
    const Function& fn, const RegInfo& ri, int32_t base,
    const std::vector<int32_t>& start, const std::vector<int32_t>& end,
    const std::vector<double>& weight, const std::vector<uint8_t>& spilled,
    const std::vector<uint8_t>& needs_save,
    const std::vector<uint32_t>& def_block, bool stress, RndFn& rnd,
    Allocation& out, std::string* err) {
  const size_t nv = fn.insts.size();
  int64_t off = base;
  auto slot = [&](int64_t bytes, int64_t align) {
    off = (off + align - 1) / align * align;
    const int64_t o = off;
    off += bytes;
    return (int32_t)(o < kMaxFrame ? o : 0);
  };
  {
    std::vector<uint32_t> want;
    for (uint32_t v = 0; v < nv; ++v)
      if (spilled[v] || needs_save[v]) want.push_back(v);
    sort_by_start(want, start);
    using Busy = std::pair<int32_t, uint32_t>;  // (end, value)
    std::priority_queue<Busy, std::vector<Busy>, std::greater<Busy>> busy;
    std::vector<std::pair<int, std::vector<int32_t>>> free_slots;  // by size
    std::vector<int32_t> at(nv, 0);
    for (uint32_t v : want) {
      const int bytes = value_bytes(fn.insts[v].type, ri);
      while (!busy.empty() && busy.top().first < start[v]) {
        const uint32_t u = busy.top().second;
        slot_bucket(free_slots, value_bytes(fn.insts[u].type, ri))
            .push_back(at[u]);
        busy.pop();
      }
      std::vector<int32_t>& fs = slot_bucket(free_slots, bytes);
      if (!fs.empty() && (!stress || rnd(2) == 0)) {
        at[v] = fs.back();
        fs.pop_back();
      } else {
        at[v] = slot(bytes, bytes);
      }
      busy.push({end[v], v});
      if (spilled[v]) {
        out.loc[v] = Loc::sp(at[v]);
        ++out.nspilled;
        out.spill_cost += weight[v];
      } else {
        out.save_slot[v] = at[v];
      }
    }
  }
  for (uint32_t v = 0; v < nv; ++v)
    if (fn.insts[v].op == Op::Alloca && def_block[v] != kNone)
      out.alloca_off[v] = slot((int)fn.insts[v].a, (int)fn.insts[v].b);
  if (off > kMaxFrame) {
    if (err) *err = "stack frame larger than 1 GiB";
    return false;
  }
  out.frame_bytes = (int32_t)(off - base);
  return true;
}

#undef VECLIFT_REGALLOC_NOINLINE

}  // namespace

bool allocate(const Function& fn, const RegInfo& ri_in, int32_t base,
              Allocation& out, std::string* err, uint64_t stress) {
  // Stress mode (tests): a shuffled and often shortened register order,
  // and hints that are dropped or rotated, so that operands and results
  // alias in every combination and values spill often.
  RegInfo ri = ri_in;
  uint64_t rs = stress;
  auto rnd = [&](uint32_t n) {
    uint64_t z = (rs += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ (z >> 31)) % n);
  };
  if (stress) {
    for (int cls = 0; cls < 2; ++cls) {
      int8_t* o = ri.order[cls];
      for (int i = ri.norder[cls] - 1; i > 0; --i)
        std::swap(o[i], o[rnd((uint32_t)i + 1)]);
      if (rnd(2)) ri.norder[cls] = 1 + (int)rnd(3);
    }
  }
  const size_t nv = fn.insts.size(), nb = fn.blocks.size();
  out = Allocation();
  const std::vector<uint32_t> rpo_order = rpo(fn);
  const std::vector<uint32_t> idom = dominators(fn, rpo_order);

  // Predecessors of each block that a path reaches, in reverse post-order.
  // A branch with both edges to one block lists it twice, consecutively.
  std::vector<std::vector<uint32_t>> preds(nb);
  for (uint32_t b : rpo_order) {
    Function::Edge e[2];
    const int ns = fn.succs(fn.insts[fn.blocks[b].insts.back()], e);
    for (int k = 0; k < ns; ++k) preds[e[k].block].push_back(b);
  }
  std::vector<uint8_t> cold;
  std::vector<uint32_t> order;  // allocation positions
  compute_block_order(fn, rpo_order, idom, preds, cold, order, out.order);

  // Loop depth (natural loops of back edges).
  std::vector<int> depth;
  compute_loop_depths(fn, rpo_order, idom, order, preds, cold, depth,
                      out.loop_head);

  // Compares that the next instruction lowers (can_fuse_cmp). Such a Cmp
  // gets no interval, and its operands are read at that instruction.
  out.fused.assign(nv, 0);
  {
    std::vector<uint32_t> uses(nv, 0);
    for (uint32_t b : order)
      for (uint32_t id : fn.blocks[b].insts)
        for_each_operand(fn, fn.insts[id], [&](uint32_t u) { ++uses[u]; });
    for (uint32_t b : order) {
      const std::vector<uint32_t>& is = fn.blocks[b].insts;
      for (size_t i = 1; i < is.size(); ++i)
        if (uses[is[i - 1]] == 1 &&
            can_fuse_cmp(fn, fn.insts[is[i]], is[i - 1], ri))
          out.fused[is[i - 1]] = 1;
    }
  }
  // Address Adds that x86-64 folds into every access that uses them
  // (addr_fold). Such an Add gets no interval and no code: each access
  // reads its base instead.
  std::vector<uint8_t> afold(nv, 0);
  if (!ri.a64) {
    for (uint32_t b : order)
      for (uint32_t id : fn.blocks[b].insts)
        if (addr_fold(fn, fn.insts[id], ri)) afold[id] = 1;
    for (uint32_t b : order)
      for (uint32_t id : fn.blocks[b].insts) {
        const Inst& in = fn.insts[id];
        const bool mem = is_mem_op(in.op);
        for_each_operand(fn, in, [&](uint32_t u) {
          if (!mem || (is_store(in.op) && u == in.c)) afold[u] = 0;
        });
      }
  }
  // Calls f(u, late) for each register operand u of instruction id, with
  // late = 2 when the next instruction (2 positions on) reads it for a
  // fused Cmp id. A fused Cmp operand is never read from a register; for a
  // folded address Add, its base is read.
  auto reads = [&](uint32_t id, auto&& f) {
    const int32_t late = out.fused[id] ? 2 : 0;
    for_each_reg_operand(fn, fn.insts[id], ri, [&](uint32_t u) {
      if (afold[u])
        f(fn.insts[u].a, late);
      else if (!out.fused[u])
        f(u, late);
    });
  };

  // Positions.
  std::vector<int32_t> ipos(nv, -1), bstart(nb, -1), bend(nb, -1);
  std::vector<uint32_t> def_block(nv, kNone);
  int32_t pos = 0;
  for (uint32_t b : order) {
    bstart[b] = pos;
    for (uint32_t p : fn.blocks[b].params) {
      ipos[p] = pos;
      def_block[p] = b;
    }
    pos += 2;
    for (uint32_t id : fn.blocks[b].insts) {
      ipos[id] = pos;
      def_block[id] = b;
      pos += 2;
    }
    bend[b] = pos - 2;
  }

  // Intervals and spill weights.
  std::vector<int32_t> start(nv, -1), end(nv, -1);
  std::vector<double> weight(nv, 0.0);
  auto freq = [&](uint32_t b) {
    double f = cold[b] ? 1.0 / 64 : 1.0;
    for (int i = 0; i < depth[b] && i < 6; ++i) f *= 8.0;
    return f;
  };
  out.freq.assign(nb, 0.0);
  for (uint32_t b : order) out.freq[b] = freq(b);
  for (uint32_t b : order) {
    const BlockData& bd = fn.blocks[b];
    const double f = freq(b);
    for (uint32_t p : bd.params) {
      start[p] = end[p] = ipos[p];
      weight[p] += f;
    }
    for (uint32_t id : bd.insts) {
      const Inst& in = fn.insts[id];
      if (in.type != Type::Void && !is_store(in.op) && !out.fused[id] &&
          !afold[id]) {
        start[id] = end[id] = ipos[id];
        weight[id] += f;
      }
      reads(id, [&](uint32_t u, int32_t late) {
        end[u] = std::max(end[u], ipos[id] + late);
        weight[u] += f;
      });
    }
  }
  std::vector<uint8_t> used(nv, 0);
  for (uint32_t b : order)
    for (uint32_t id : fn.blocks[b].insts)
      reads(id, [&](uint32_t u, int32_t) { used[u] = 1; });
  // Liveness, one value at a time: from each use outside the defining
  // block, walk predecessors back to the definition. v is live into every
  // block it reaches and live out of each such block's predecessors. The
  // cost is the size of the live ranges, where a bit matrix of blocks by
  // values (iterated to a fixed point) is quadratic in the function size.
  {
    std::vector<uint32_t> ustart(nv + 1, 0), ublock;
    for (uint32_t b : order)
      for (uint32_t id : fn.blocks[b].insts)
        reads(id, [&](uint32_t u, int32_t) {
          if (def_block[u] != b) ++ustart[u + 1];
        });
    for (size_t v = 0; v < nv; ++v) ustart[v + 1] += ustart[v];
    ublock.resize(ustart[nv]);
    std::vector<uint32_t> fill(ustart.begin(), ustart.end() - 1);
    for (uint32_t b : order)
      for (uint32_t id : fn.blocks[b].insts)
        reads(id, [&](uint32_t u, int32_t) {
          if (def_block[u] != b) ublock[fill[u]++] = b;
        });
    std::vector<uint32_t> seen(nb, kNone), work;
    for (uint32_t v = 0; v < nv; ++v) {
      if (ustart[v] == ustart[v + 1]) continue;
      work.assign(ublock.begin() + ustart[v], ublock.begin() + ustart[v + 1]);
      while (!work.empty()) {
        const uint32_t b = work.back();
        work.pop_back();
        if (seen[b] == v) continue;
        seen[b] = v;
        end[v] = std::max(end[v], bstart[b]);
        for (uint32_t p : preds[b]) {
          end[v] = std::max(end[v], bend[p]);
          if (def_block[v] != p && seen[p] != v) work.push_back(p);
        }
      }
    }
  }

  // Calls.
  std::vector<int32_t> call_pos;
  std::vector<uint32_t> call_id;
  // call_freq[k]: how often calls [0, k) run in all.
  std::vector<double> call_freq{0.0};
  for (uint32_t b : order)
    for (uint32_t id : fn.blocks[b].insts)
      if (fn.insts[id].op == Op::Call) {
        call_pos.push_back(ipos[id]);
        call_id.push_back(id);
        call_freq.push_back(call_freq.back() + freq(b));
      }
  auto crosses = [&](uint32_t v) {
    auto it = std::upper_bound(call_pos.begin(), call_pos.end(), start[v]);
    return it != call_pos.end() && *it < end[v];
  };
  // How often the calls inside v's interval run.
  auto calls_freq = [&](uint32_t v) {
    const size_t a =
        (size_t)(std::upper_bound(call_pos.begin(), call_pos.end(), start[v]) -
                 call_pos.begin());
    const size_t z =
        (size_t)(std::lower_bound(call_pos.begin(), call_pos.end(), end[v]) -
                 call_pos.begin());
    return z > a ? call_freq[z] - call_freq[a] : 0.0;
  };
  // Saving v in a caller-saved register costs a reload after each call
  // and either a store before each call or one store where v is defined.
  auto at_def = [&](uint32_t v) { return freq(def_block[v]) < calls_freq(v); };
  auto saves_cost = [&](uint32_t v) {
    const double c = calls_freq(v);
    return c + std::min(c, freq(def_block[v]));
  };

  // Hints.
  std::vector<uint32_t> flows_to(nv, kNone);  // an edge arg -> its param
  for (uint32_t b : order) {
    Function::Edge e[2];
    const int ns = fn.succs(fn.insts[fn.blocks[b].insts.back()], e);
    for (int k = 0; k < ns; ++k)
      for (uint32_t i = 0; i < e[k].n; ++i)
        if (flows_to[e[k].args[i]] == kNone)
          flows_to[e[k].args[i]] = fn.blocks[e[k].block].params[i];
  }
  std::vector<int8_t> abi_hint(nv, -1);
  auto allocatable = [&](int cls, int r) {
    for (int i = 0; i < ri.norder[cls]; ++i)
      if (ri.order[cls][i] == r) return true;
    return false;
  };
  {
    // Entry params: their incoming registers.
    int ni = 0, nf = 0;
    const std::vector<uint32_t>& ep = fn.blocks[0].params;
    for (size_t i = 0; i < ep.size(); ++i) {
      const int cls = reg_class(fn.insts[ep[i]].type);
      const int slot = ri.positional ? (int)i : (cls ? nf : ni);
      if (slot < ri.nargs[cls] && allocatable(cls, ri.args[cls][slot]))
        abi_hint[ep[i]] = ri.args[cls][slot];
      (cls ? nf : ni)++;
    }
    for (uint32_t b : order)
      for (uint32_t id : fn.blocks[b].insts) {
        const Inst& in = fn.insts[id];
        if (in.op == Op::Call) {
          int ci = 0, cf = 0;
          const uint32_t* a = fn.call_args(in);
          for (uint32_t i = 0; i < in.b; ++i) {
            const int cls = reg_class(fn.insts[a[i]].type);
            const int slot = ri.positional ? (int)i : (cls ? cf : ci);
            if (slot < ri.nargs[cls] && abi_hint[a[i]] < 0 &&
                allocatable(cls, ri.args[cls][slot]))
              abi_hint[a[i]] = ri.args[cls][slot];
            (cls ? cf : ci)++;
          }
          if (in.type != Type::Void &&
              allocatable(reg_class(in.type), ri.ret[reg_class(in.type)]))
            abi_hint[id] = ri.ret[reg_class(in.type)];
        } else if (in.op == Op::Ret && in.a != kNone) {
          const int cls = reg_class(fn.insts[in.a].type);
          if (abi_hint[in.a] < 0 && allocatable(cls, ri.ret[cls]))
            abi_hint[in.a] = ri.ret[cls];
        }
      }
  }

  // Linear scan.
  std::vector<uint32_t> ivs;
  ivs.reserve(nv);
  out.loc.assign(nv, Loc());
  out.save_slot.assign(nv, -1);
  out.alloca_off.assign(nv, -1);
  out.call_saves.assign(nv, {});
  for (uint32_t b : order) {
    for (uint32_t p : fn.blocks[b].params)
      if (used[p]) ivs.push_back(p);
    for (uint32_t id : fn.blocks[b].insts)
      if (start[id] >= 0 && used[id]) ivs.push_back(id);
  }
  sort_by_start(ivs, start);

  uint32_t owner[2][32];
  for (auto& o : owner)
    for (uint32_t& x : o) x = kNone;
  std::vector<uint32_t> active;
  std::vector<uint8_t> needs_save(nv, 0);
  std::vector<uint8_t> spilled(nv, 0);
  auto is_callee = [&](int cls, int r) {
    return (ri.callee_saved[cls] >> r) & 1u;
  };
  auto preserves = [&](int cls, int r, uint32_t v) {
    return is_callee(cls, r) &&
           ri.callee_saved_bytes[cls] >= value_bytes(fn.insts[v].type, ri);
  };
  auto spill_weight = [&](uint32_t v) {
    return weight[v] / (double)(end[v] - start[v] + 2);
  };
  // Values that a move builds in its destination register alone, from
  // nothing but registers that hold their values all along (remat_inst):
  // constants (an f64 from an immediate or a pc-relative literal pool),
  // allocas (sp plus an offset), splats of a constant, and Add(base, k)
  // for an immediate k. An Add qualifies only while base outlives it, so
  // that base's location is valid at each of its uses; base must also end
  // in a register, or be built again itself (checked after the scan).
  // Branch and call arguments are moved in parallel with other values,
  // and such a move could overwrite base before the Add reads it: an Add
  // used there keeps a stack slot.
  std::vector<uint8_t> arg_use(nv, 0);
  for (uint32_t b : order)
    for (uint32_t id : fn.blocks[b].insts) {
      const Inst& in = fn.insts[id];
      if (in.op == Op::Call || in.op == Op::Br || in.op == Op::BrCond)
        for_each_operand(fn, in, [&](uint32_t u) { arg_use[u] = 1; });
    }
  auto remat = [&](uint32_t v) {
    const Inst& in = fn.insts[v];
    switch (remat_inst(fn, in, ri)) {
      case Remat::None:
        return false;
      case Remat::Add:
        return !arg_use[v] && start[in.a] >= 0 && start[in.a] <= start[v] &&
               end[in.a] > end[v];
      default:
        return true;
    }
  };

  // How many callee-saved registers each class can allocate.
  int callee_count[2] = {0, 0};
  for (int cls = 0; cls < 2; ++cls)
    for (int i = 0; i < ri.norder[cls]; ++i)
      callee_count[cls] += is_callee(cls, ri.order[cls][i]);
  // Whether some register that a call preserves can hold v.
  auto can_preserve = [&](uint32_t v) {
    const int cls = reg_class(fn.insts[v].type);
    return callee_count[cls] > 0 &&
           ri.callee_saved_bytes[cls] >= value_bytes(fn.insts[v].type, ri);
  };
  // Values that cross a call, that no preserved register can hold, and
  // that cost more to save around their calls than to load at each use:
  // the scan gives up any free register that it finds for such a value,
  // for its stack slot. They go to their slots directly. They take no
  // part in the choice below of which values keep their registers, where
  // they would take places from values that save more, and they never
  // push another value out of its register.
  std::vector<uint8_t> to_slot(nv, 0);
  if (!stress)
    for (uint32_t v : ivs)
      to_slot[v] = !remat(v) && crosses(v) && !can_preserve(v) &&
                   saves_cost(v) > weight[v];

  // Callee-saved registers go first to the values that cross calls, by
  // what they save: without one, a value costs the cheaper of saving it
  // around its calls and keeping it in its stack slot. Taken in start
  // order, they would go to whichever values start first, so that a value
  // crossing one cold call could take the register that a hot loop's
  // values need. Taken greedily by what each value saves, a long interval
  // could take a register that several hot values need for less time (a
  // value used in one loop and live through two others whose values cross
  // a call each trip). So the registers go to the set of values that
  // saves the most in total, with no more values over any point than
  // there are registers (pick_intervals). In start order, each value of
  // that set then finds a register free, because an interval graph needs
  // no more colors than its largest overlap. A reservation is a
  // preference: the scan below keeps other values off a reserved register
  // while its interval runs.
  struct Resv {
    int32_t start, end;
    uint32_t v;
  };
  // Per register [cls * 32 + reg]: reservations in start order, which is
  // the order that the values are taken in. They never overlap.
  std::vector<std::vector<Resv>> resv(64);
  std::vector<int8_t> pre(nv, -1);
  // Whether a reservation of (cls, r) other than v's overlaps v: the last
  // one that starts before v ends, if that one ends after v starts.
  auto reserved = [&](int cls, int r, uint32_t v) {
    const std::vector<Resv>& rs = resv[(size_t)(cls * 32 + r)];
    auto it =
        std::lower_bound(rs.begin(), rs.end(), end[v],
                         [](const Resv& x, int32_t e) { return x.start < e; });
    if (it == rs.begin()) return false;
    --it;
    return it->v != v && it->end > start[v];
  };
  if (!call_pos.empty()) {
    for (int cls = 0; cls < 2; ++cls) {
      const int k = callee_count[cls];
      std::vector<uint32_t> cand;
      std::vector<int32_t> cs, ce;
      std::vector<double> cw;
      for (uint32_t v : ivs) {
        if (reg_class(fn.insts[v].type) != cls || !crosses(v) || remat(v) ||
            ri.callee_saved_bytes[cls] < value_bytes(fn.insts[v].type, ri))
          continue;
        if (stress && rnd(2) == 0) continue;
        cand.push_back(v);
        cs.push_back(start[v]);
        ce.push_back(end[v]);
        cw.push_back(std::min(saves_cost(v), weight[v]));
      }
      const std::vector<uint8_t> pick = pick_intervals(cs, ce, cw, k);
      for (size_t j = 0; j < cand.size(); ++j) {  // in start order
        if (!pick[j]) continue;
        const uint32_t v = cand[j];
        for (int i = 0; i < ri.norder[cls]; ++i) {
          const int r = ri.order[cls][i];
          if (!preserves(cls, r, v) || reserved(cls, r, v)) continue;
          resv[(size_t)(cls * 32 + r)].push_back(Resv{start[v], end[v], v});
          pre[v] = (int8_t)r;
          break;
        }
      }
    }
  }

  // Which values keep a register where more values are live than there
  // are registers. Spilling by weight over length alone gives up a value
  // that lives long and is used all along (a base address) to values that
  // live briefly; with one location per value, each of its uses then
  // loads it. The set of values that saves the most loads in total, with
  // no more values over any point than there are registers, keeps them
  // (pick_intervals); the scan spills values outside it first. A value
  // that never overlaps a point where more values are live than there are
  // registers competes with none: it is kept, and left out of that
  // (slower) choice. A value that crosses a call without a reserved
  // register saves only what it saves over its stack slot once it is
  // saved around its calls; one that saves nothing is never kept.
  std::vector<uint8_t> is_remat(nv, 0);
  for (uint32_t v : ivs) is_remat[v] = remat(v) ? 1 : 0;
  std::vector<uint8_t> keep =
      compute_kept_set(fn, ri, ivs, start, end, weight, to_slot, pre, call_pos,
                       call_freq, def_block, out.freq, is_remat, stress != 0);
  // A value that is built again where it is used costs little to spill,
  // where another value costs a store and a load at each use: when the
  // scan must spill, such a value goes with the values outside the kept
  // set. (Constants keep their place; they usually die soon.)
  for (uint32_t v : ivs)
    if (remat(v) && !fn.is_const(v)) keep[v] = 0;
  // A value that holds a reservation but is not kept gives it up: the
  // kept values save more, and its reservation would keep them off the
  // register before it starts.
  for (std::vector<Resv>& rs : resv)
    rs.erase(std::remove_if(rs.begin(), rs.end(),
                            [&](const Resv& x) {
                              if (keep[x.v]) return false;
                              pre[x.v] = -1;
                              return true;
                            }),
             rs.end());

  for (uint32_t v : ivs) {
    // Expire.
    size_t w = 0;
    for (uint32_t a : active) {
      if (end[a] <= start[v]) {
        const Loc& l = out.loc[a];
        owner[reg_class(fn.insts[a].type)][l.reg] = kNone;
      } else {
        active[w++] = a;
      }
    }
    active.resize(w);

    if (to_slot[v]) {
      spilled[v] = 1;
      continue;
    }
    const int cls = reg_class(fn.insts[v].type);
    const bool cx = crosses(v);
    // Hints in order of preference, plus registers to avoid when an A64 vector
    // instruction cannot overwrite an operand without a scratch copy.
    int hints[4];
    int nh = 0;
    uint32_t avoid = 0;
    {
      const Inst& in = fn.insts[v];
      auto avoid_op = [&](uint32_t u) {
        if (u != kNone && u < nv && out.loc[u].kind == Loc::Reg &&
            reg_class(fn.insts[u].type) == cls)
          avoid |= 1u << out.loc[u].reg;
      };
      if (ri.a64 && in.op == Op::Fma && in.type == Type::F64V) {
        avoid_op(in.a);
        avoid_op(in.b);
      } else if (ri.a64 && in.op == Op::Vgather) {
        avoid_op(in.b);
      }
      if (in.op == Op::Param) {
        // The registers of the arguments already placed, from the edges
        // that run most often first: a cold path's moves cost little.
        // Keeps the four hottest.
        std::pair<double, int> hr[4];
        int n = 0;
        const std::vector<uint32_t>& ps = preds[in.a];
        for (size_t j = 0; j < ps.size(); ++j) {
          // A branch with both edges to in.a is listed twice.
          const uint32_t p = ps[j];
          if (j > 0 && ps[j - 1] == p) continue;
          Function::Edge e[2];
          const int ns = fn.succs(fn.insts[fn.blocks[p].insts.back()], e);
          for (int k = 0; k < ns; ++k) {
            if (e[k].block != in.a) continue;
            const Loc& l = out.loc[e[k].args[in.b]];
            if (l.kind != Loc::Reg) continue;
            const std::pair<double, int> c = {-freq(p), l.reg};
            if (n < 4) {
              hr[n++] = c;
            } else {
              int w = 0;
              for (int i = 1; i < 4; ++i)
                if (hr[i].first > hr[w].first) w = i;
              if (c.first < hr[w].first) hr[w] = c;
            }
          }
        }
        for (int i = 1; i < n; ++i) {
          const auto key = hr[i];
          int j = i;
          while (j > 0 && key.first < hr[j - 1].first) {
            hr[j] = hr[j - 1];
            --j;
          }
          hr[j] = key;
        }
        for (int i = 0; i < n; ++i) hints[nh++] = hr[i].second;
      } else {
        // The register of the parameter that v flows to, when that is
        // already placed (a loop header's, for a value on the back edge):
        // then the edge needs no move, on every trip of the loop.
        if (flows_to[v] != kNone && out.loc[flows_to[v]].kind == Loc::Reg)
          hints[nh++] = out.loc[flows_to[v]].reg;
        // Then an operand that dies at v: the result can overwrite it.
        if (in.op != Op::Call && !is_mem_op(in.op) && in.op != Op::Vgather &&
            in.op != Op::Alloca && !fn.is_const(v)) {
          auto dying = [&](uint32_t u) {
            if (u != kNone && u < nv && end[u] == start[v] &&
                out.loc[u].kind == Loc::Reg &&
                reg_class(fn.insts[u].type) == cls && nh < 4 &&
                !(avoid & (1u << out.loc[u].reg)))
              hints[nh++] = out.loc[u].reg;
          };
          if (in.op == Op::Fma && ri.a64 && in.type == Type::F64V) {
            dying(in.c);
          } else {
            dying(in.a);
            if (in.op == Op::Fma) dying(in.c);
          }
        }
      }
      if (abi_hint[v] >= 0 && nh < 4) hints[nh++] = abi_hint[v];
      if (stress && nh > 0) {
        if (rnd(3) == 0)
          nh = 0;
        else
          std::rotate(hints, hints + rnd((uint32_t)nh), hints + nh);
      }
    }
    int pick = -1;
    auto try_reg = [&](int r, bool want_preserved, bool skip_avoid = true) {
      if (skip_avoid && (avoid & (1u << r))) return false;
      if (owner[cls][r] != kNone || reserved(cls, r, v)) return false;
      if (want_preserved && !preserves(cls, r, v)) return false;
      pick = r;
      return true;
    };
    if (pre[v] >= 0) try_reg(pre[v], true, false);
    if (cx) {
      for (int i = 0; i < nh && pick < 0; ++i)
        if (allocatable(cls, hints[i])) try_reg(hints[i], true);
      for (int i = 0; i < ri.norder[cls] && pick < 0; ++i)
        try_reg(ri.order[cls][i], true);
    }
    for (int i = 0; i < nh && pick < 0; ++i)
      if (allocatable(cls, hints[i])) try_reg(hints[i], false);
    for (int i = 0; i < ri.norder[cls] && pick < 0; ++i)
      try_reg(ri.order[cls][i], false);
    if (pick < 0 && avoid) {
      if (cx) {
        for (int i = 0; i < ri.norder[cls] && pick < 0; ++i)
          try_reg(ri.order[cls][i], true, false);
      }
      for (int i = 0; i < ri.norder[cls] && pick < 0; ++i)
        try_reg(ri.order[cls][i], false, false);
    }
    if (pick >= 0 && cx && !preserves(cls, pick, v) &&
        (stress ? rnd(2) == 0 : remat(v) || saves_cost(v) > weight[v])) {
      // Saving v around each call costs more than keeping it in its stack
      // slot, where each use loads it (or than building the constant at
      // each use).
      spilled[v] = 1;
      continue;
    }
    if (pick < 0) {
      // Spill the active interval of this class (or v) with the least
      // weight over length, outside the kept set if there is one. Kept
      // values meet here where registers are reserved for values that
      // start later. Among values on the same side of the kept set, one in
      // the callee-saved register reserved for it stays: it was chosen for
      // what it saves across calls, and a base address used all along
      // would otherwise give way to a brief value (by weight over length
      // it is the cheapest). No value outside the kept set holds a
      // reservation: each such value gave its reservation up above.
      uint32_t victim = v;
      auto held = [&](uint32_t a) {
        return a != v && pre[a] >= 0 && out.loc[a].reg == pre[a];
      };
      auto better = [&](uint32_t a, uint32_t b) {
        if (keep[a] != keep[b]) return keep[a] < keep[b];
        if (held(a) != held(b)) return held(b);
        return spill_weight(a) < spill_weight(b);
      };
      for (uint32_t a : active)
        if (reg_class(fn.insts[a].type) == cls && better(a, victim)) victim = a;
      if (victim != v) {
        pick = out.loc[victim].reg;
        spilled[victim] = 1;
        needs_save[victim] = 0;
        out.loc[victim] = Loc();
        active.erase(std::find(active.begin(), active.end(), victim));
      } else {
        spilled[v] = 1;
        continue;
      }
    }
    out.loc[v] = Loc::r(pick);
    owner[cls][pick] = v;
    out.used[cls] |= 1u << pick;
    if (cx && !preserves(cls, pick, v)) needs_save[v] = 1;
    active.push_back(v);
  }

  for (uint32_t v = 0; v < nv; ++v)
    if (afold[v]) out.loc[v] = Loc::imm(v);
  // In start order, so that an Add's base has its location first.
  for (uint32_t v : ivs)
    if (spilled[v] && remat(v)) {
      const Inst& in = fn.insts[v];
      if (in.op == Op::Add && out.loc[in.a].kind != Loc::Reg &&
          out.loc[in.a].kind != Loc::Imm)
        continue;  // base is in a slot: v keeps one too
      spilled[v] = 0;
      out.loc[v] = Loc::imm(v);
    }

  if (!layout_frame_slots(fn, ri, base, start, end, weight, spilled, needs_save,
                          def_block, stress != 0, rnd, out, err))
    return false;

  out.save_at_def.assign(nv, 0);
  for (uint32_t v = 0; v < nv; ++v) {
    if (!crosses(v)) continue;
    if (needs_save[v])
      out.call_cost += saves_cost(v);
    else if (out.loc[v].kind != Loc::Reg)
      out.call_cost += weight[v];
  }
  for (uint32_t v = 0; v < nv; ++v) {
    if (!needs_save[v]) continue;
    out.save_at_def[v] = at_def(v);
    auto it = std::upper_bound(call_pos.begin(), call_pos.end(), start[v]);
    for (; it != call_pos.end() && *it < end[v]; ++it)
      out.call_saves[call_id[(size_t)(it - call_pos.begin())]].push_back(v);
  }
  return true;
}

bool verify_allocation(const Function& fn, const RegInfo& ri, int32_t base,
                       const Allocation& al, std::string* err) {
  const uint32_t nv = (uint32_t)fn.insts.size();
  const uint32_t nb = (uint32_t)fn.blocks.size();
  if (nb == 0) return verify_fail(err, "no blocks");
  if (al.loc.size() != nv || al.save_slot.size() != nv ||
      al.alloca_off.size() != nv || al.save_at_def.size() != nv ||
      al.fused.size() != nv || al.call_saves.size() != nv)
    return verify_fail(err, "per-value array size mismatch");
  if (al.loop_head.size() != nb || al.freq.size() != nb)
    return verify_fail(err, "per-block array size mismatch");

  const std::vector<uint32_t> reach = rpo(fn);
  std::vector<uint8_t> is_reach(nb, 0);
  for (uint32_t b : reach) is_reach[b] = 1;
  if (al.order.empty() || al.order[0] != 0)
    return verify_fail(err, "layout order must start with entry block 0");
  std::vector<uint8_t> seen_ord(nb, 0);
  for (uint32_t b : al.order) {
    if (b >= nb)
      return verify_fail(err, "layout order contains out-of-range block");
    if (seen_ord[b])
      return verify_fail(err, "layout order duplicates block %u", b);
    seen_ord[b] = 1;
  }
  for (uint32_t b : reach) {
    if (!seen_ord[b])
      return verify_fail(err, "reachable block %u missing from layout order",
                         b);
  }

  auto allocatable = [&](int cls, int r) {
    if (cls < 0 || cls > 1 || r < 0 || r >= 32) return false;
    for (int i = 0; i < ri.norder[cls]; ++i)
      if (ri.order[cls][i] == r) return true;
    return false;
  };
  auto preserves = [&](int cls, int r, uint32_t v) {
    return ((ri.callee_saved[cls] >> r) & 1u) &&
           ri.callee_saved_bytes[cls] >= value_bytes(fn.insts[v].type, ri);
  };
  const int64_t frame_end = (int64_t)base + al.frame_bytes;
  auto valid_slot = [&](int32_t off, uint32_t v) {
    const int bytes = value_bytes(fn.insts[v].type, ri);
    return off >= base && (off % bytes) == 0 &&
           (int64_t)off + bytes <= frame_end;
  };
  auto slots_overlap = [&](int32_t o1, int b1, int32_t o2, int b2) {
    return o1 < o2 + b2 && o2 < o1 + b1;
  };
  auto resolve_imm_base = [&](uint32_t u, uint32_t* root_out) {
    uint32_t steps = 0;
    while (u < nv && al.loc[u].kind == Loc::Imm && fn.insts[u].op == Op::Add) {
      if (++steps > nv) return false;
      u = fn.insts[u].a;
    }
    *root_out = u < nv ? u : kNone;
    return true;
  };

  // Validate per-value locations and fused-compare adjacency.
  std::vector<uint32_t> def_blk(nv, kNone);
  for (uint32_t b : al.order) {
    for (uint32_t p : fn.blocks[b].params) def_blk[p] = b;
    const auto& bi = fn.blocks[b].insts;
    for (size_t i = 0; i < bi.size(); ++i) {
      const uint32_t v = bi[i];
      def_blk[v] = b;
      if (al.fused[v]) {
        if (i + 1 >= bi.size() || !can_fuse_cmp(fn, fn.insts[bi[i + 1]], v, ri))
          return verify_fail(err, "fused cmp v%u not followed by fusable user",
                             v);
      }
    }
  }
  struct AllocaRange {
    int64_t off, bytes;
    uint32_t v;
  };
  std::vector<AllocaRange> allocas;
  for (uint32_t v = 0; v < nv; ++v) {
    if (def_blk[v] == kNone) continue;
    const Inst& in = fn.insts[v];
    if (in.op == Op::Alloca) {
      const int64_t off = al.alloca_off[v];
      const int64_t bytes = in.a;
      const int64_t align = in.b;
      if (off < base || align <= 0 || (off % align) != 0 ||
          off + bytes > frame_end)
        return verify_fail(err, "v%u has invalid alloca_off %lld", v,
                           (long long)off);
      for (const AllocaRange& prev : allocas) {
        if (off < prev.off + prev.bytes && prev.off < off + bytes)
          return verify_fail(err, "alloca overlap between v%u and v%u", v,
                             prev.v);
      }
      allocas.push_back({off, bytes, v});
    }
    if (in.type == Type::Void) continue;
    const Loc& loc = al.loc[v];
    const int cls = reg_class(in.type);
    if (loc.kind == Loc::Reg) {
      if (!allocatable(cls, loc.reg))
        return verify_fail(err, "v%u assigned non-allocatable reg %d", v,
                           loc.reg);
    } else if (loc.kind == Loc::Sp) {
      if (!valid_slot(loc.off, v))
        return verify_fail(err, "v%u has invalid spill slot %d", v, loc.off);
    } else if (loc.kind == Loc::Imm) {
      if (remat_inst(fn, in, ri) == Remat::None)
        return verify_fail(
            err, "v%u marked Loc::Imm but is not rematerializable", v);
      if (loc.off != (int32_t)v)
        return verify_fail(err, "v%u Loc::Imm references wrong instruction v%d",
                           v, loc.off);
      uint32_t root = kNone;
      if (!resolve_imm_base(v, &root))
        return verify_fail(err, "cyclic Loc::Imm Add chain at v%u", v);
      if (in.op == Op::Add) {
        if (root == kNone)
          return verify_fail(err, "invalid Loc::Imm base for v%u", v);
        const Loc::Kind rk = al.loc[root].kind;
        if (rk != Loc::Reg && rk != Loc::Imm &&
            !(rk == Loc::Sp && addr_fold(fn, in, ri)))
          return verify_fail(err, "Loc::Imm Add v%u base v%u has invalid loc",
                             v, root);
      }
    } else if (loc.kind == Loc::Fp) {
      return verify_fail(err, "unexpected Loc::Fp for v%u", v);
    }
    if (al.save_slot[v] >= 0) {
      if (loc.kind != Loc::Reg)
        return verify_fail(err, "non-register v%u has save_slot", v);
      if (!valid_slot(al.save_slot[v], v))
        return verify_fail(err, "v%u has invalid save_slot %d", v,
                           al.save_slot[v]);
    }
  }
  if (!allocas.empty()) {
    for (uint32_t v = 0; v < nv; ++v) {
      if (def_blk[v] == kNone || fn.insts[v].type == Type::Void) continue;
      const int64_t bv = value_bytes(fn.insts[v].type, ri);
      const auto check_slot = [&](int64_t off, const char* kind) {
        for (const AllocaRange& a : allocas) {
          if (off < a.off + a.bytes && a.off < off + bv)
            return verify_fail(err, "%s of v%u overlaps alloca v%u", kind, v,
                               a.v);
        }
        return true;
      };
      if (al.loc[v].kind == Loc::Sp && !check_slot(al.loc[v].off, "spill slot"))
        return false;
      if (al.save_slot[v] >= 0 && !check_slot(al.save_slot[v], "save_slot"))
        return false;
    }
  }

  // Independent exact backward liveness over reachable blocks.
  auto collect_uses = [&](uint32_t id, auto&& cb) {
    const Inst& in = fn.insts[id];
    if (in.op == Op::Br || in.op == Op::BrCond) {
      if (in.op == Op::BrCond && in.a != kNone) cb(in.a);
      Function::Edge e[2];
      const int ns = fn.succs(in, e);
      for (int k = 0; k < ns; ++k)
        for (uint32_t i = 0; i < e[k].n; ++i) cb(e[k].args[i]);
      return;
    }
    for_each_reg_operand(fn, in, ri, cb);
  };
  auto is_tracked_use = [&](uint32_t u) {
    return u < nv && !al.fused[u] && fn.insts[u].type != Type::Void;
  };

  std::vector<std::vector<uint32_t>> live_in(nb), live_out(nb);
  auto add_unique = [](std::vector<uint32_t>& s, uint32_t v) {
    for (uint32_t x : s)
      if (x == v) return false;
    s.push_back(v);
    return true;
  };
  auto remove_val = [](std::vector<uint32_t>& s, uint32_t v) {
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i] == v) {
        s[i] = s.back();
        s.pop_back();
        return;
      }
    }
  };
  bool changed = true;
  std::vector<uint32_t> cur;
  while (changed) {
    changed = false;
    for (size_t idx = al.order.size(); idx-- > 0;) {
      const uint32_t b = al.order[idx];
      if (!is_reach[b]) continue;
      Function::Edge e[2];
      const int ns = fn.succs(fn.insts[fn.blocks[b].insts.back()], e);
      std::vector<uint32_t> out_b;
      for (int k = 0; k < ns; ++k) {
        const uint32_t t = e[k].block;
        const auto& tp = fn.blocks[t].params;
        for (uint32_t v : live_in[t]) {
          bool is_p = false;
          for (uint32_t p : tp) is_p |= (p == v);
          if (!is_p) add_unique(out_b, v);
        }
      }
      if (out_b.size() != live_out[b].size()) {
        live_out[b] = out_b;
        changed = true;
      }
      cur = live_out[b];
      const auto& bi = fn.blocks[b].insts;
      for (size_t ii = bi.size(); ii-- > 0;) {
        const uint32_t id = bi[ii];
        if (!al.fused[id]) remove_val(cur, id);
        bool cyc = false;
        collect_uses(id, [&](uint32_t u) {
          if (!is_tracked_use(u)) return;
          uint32_t r = kNone;
          if (!resolve_imm_base(u, &r)) {
            cyc = true;
            return;
          }
          if (r != kNone && is_tracked_use(r) && al.loc[r].kind != Loc::Imm)
            add_unique(cur, r);
        });
        if (cyc) return verify_fail(err, "cyclic Loc::Imm chain");
      }
      if (cur.size() != live_in[b].size()) {
        live_in[b] = std::move(cur);
        changed = true;
      }
    }
  }

  // Verify no live physical register or stack-slot conflicts and valid
  // preservation across calls.
  auto check_no_conflict = [&](uint32_t v, const std::vector<uint32_t>& live) {
    const Loc& lv = al.loc[v];
    if (lv.kind == Loc::None || lv.kind == Loc::Imm) return true;
    const int cv = reg_class(fn.insts[v].type);
    const int bv = value_bytes(fn.insts[v].type, ri);
    const int32_t sv = al.save_slot[v];
    for (uint32_t u : live) {
      if (u == v) continue;
      const Loc& lu = al.loc[u];
      if (lv.kind == Loc::Reg && lu.kind == Loc::Reg &&
          cv == reg_class(fn.insts[u].type) && lv.reg == lu.reg) {
        return verify_fail(err,
                           "register conflict between v%u and v%u on reg %d", v,
                           u, lv.reg);
      }
      const int bu = value_bytes(fn.insts[u].type, ri);
      const int32_t su = al.save_slot[u];
      if (lv.kind == Loc::Sp && lu.kind == Loc::Sp &&
          slots_overlap(lv.off, bv, lu.off, bu)) {
        return verify_fail(err, "spill slot overlap between v%u and v%u", v, u);
      }
      if (lv.kind == Loc::Sp && su >= 0 && slots_overlap(lv.off, bv, su, bu)) {
        return verify_fail(err, "spill/save slot overlap between v%u and v%u",
                           v, u);
      }
      if (sv >= 0 && lu.kind == Loc::Sp && slots_overlap(sv, bv, lu.off, bu)) {
        return verify_fail(err, "save/spill slot overlap between v%u and v%u",
                           v, u);
      }
      if (sv >= 0 && su >= 0 && slots_overlap(sv, bv, su, bu)) {
        return verify_fail(err, "save slot overlap between v%u and v%u", v, u);
      }
    }
    return true;
  };

  for (uint32_t b : al.order) {
    if (!is_reach[b]) continue;
    cur = live_out[b];
    const auto& bi = fn.blocks[b].insts;
    for (size_t ii = bi.size(); ii-- > 0;) {
      const uint32_t id = bi[ii];
      const Inst& in = fn.insts[id];
      if (in.op == Op::Call) {
        if (in.type != Type::Void && !check_no_conflict(id, cur)) return false;
        remove_val(cur, id);
        for (uint32_t sv : al.call_saves[id]) {
          if (sv >= nv || al.loc[sv].kind != Loc::Reg ||
              al.save_slot[sv] < base)
            return verify_fail(err, "invalid call_saves entry v%u at call v%u",
                               sv, id);
        }
        for (uint32_t v : cur) {
          const Loc& lv = al.loc[v];
          if (lv.kind != Loc::Reg) continue;
          const int cls = reg_class(fn.insts[v].type);
          if (preserves(cls, lv.reg, v)) continue;
          bool saved = false;
          for (uint32_t sv : al.call_saves[id]) saved |= (sv == v);
          if (!saved || al.save_slot[v] < base)
            return verify_fail(err,
                               "v%u live across call v%u in caller-saved reg "
                               "without call_save",
                               v, id);
        }
      } else if (!al.fused[id]) {
        if (in.type != Type::Void && !check_no_conflict(id, cur)) return false;
        remove_val(cur, id);
      }
      bool ok = true;
      collect_uses(id, [&](uint32_t u) {
        if (!ok || !is_tracked_use(u)) return;
        if (al.loc[u].kind == Loc::None) {
          ok = verify_fail(err, "used operand v%u at v%u has Loc::None", u, id);
          return;
        }
        uint32_t r = kNone;
        if (!resolve_imm_base(u, &r)) {
          ok = verify_fail(err, "cyclic Loc::Imm chain");
          return;
        }
        if (r == kNone || !is_tracked_use(r) || al.loc[r].kind == Loc::Imm)
          return;
        if (al.loc[r].kind == Loc::None) {
          ok = verify_fail(err, "Loc::Imm base v%u has Loc::None", r);
          return;
        }
        add_unique(cur, r);
      });
      if (!ok) return false;
    }
    const auto& bp = fn.blocks[b].params;
    for (uint32_t p : bp) {
      if (!check_no_conflict(p, cur)) return false;
      remove_val(cur, p);
    }
  }
  return true;
}

}  // namespace veclift
