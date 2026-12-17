// Linear-scan register allocation (see regalloc.hpp).
#include "regalloc.hpp"

#include <algorithm>
#include <climits>
#include <functional>
#include <map>
#include <queue>

namespace microjit {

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

bool fmov_imm8(uint64_t bits) {
  for (uint64_t imm8 = 0; imm8 < 256; ++imm8) {
    const uint64_t sign = imm8 >> 7, b = (imm8 >> 6) & 1u,
                   cd = (imm8 >> 4) & 3u, mant = imm8 & 15u;
    const uint64_t exp = (b ^ 1u) << 10 | (b ? 0xFFu : 0u) << 2 | cd;
    if ((sign << 63 | exp << 52 | mant << 48) == bits) return true;
  }
  return false;
}

namespace {

struct Bits {
  size_t words = 0;
  std::vector<uint64_t> w;
  void init(size_t n, size_t nbits) {
    words = (nbits + 63) / 64;
    w.assign(n * words, 0);
  }
  uint64_t* row(size_t i) { return &w[i * words]; }
};
inline void bset(uint64_t* r, uint32_t v) { r[v >> 6] |= 1ull << (v & 63); }
inline void bclr(uint64_t* r, uint32_t v) { r[v >> 6] &= ~(1ull << (v & 63)); }

// Arguments (and the return value) in ABI registers: the location of
// argument i of a signature, as register (>= 0) or stack offset (< 0:
// -1 - offset). Shared with the code generator through abi_arg_loc.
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

  // Cold blocks (BlockData::cold, and blocks that only cold blocks reach)
  // are emitted after the hot ones. For allocation each sits right after
  // its nearest hot dominator: a branch to it leaves every register as it
  // was at that block's end, so intervals that run into it stay short.
  std::vector<uint8_t> cold(nb, 0);
  {
    std::vector<std::vector<uint32_t>> pr(nb);
    std::vector<uint8_t> seen(nb, 0);
    for (uint32_t b : rpo_order) {
      Function::Edge e[2];
      const int ns = fn.succs(fn.insts[fn.blocks[b].insts.back()], e);
      for (int k = 0; k < ns; ++k) pr[e[k].block].push_back(b);
    }
    for (uint32_t b : rpo_order) {
      seen[b] = 1;
      if (b == 0) continue;
      bool all_cold = !pr[b].empty();
      for (uint32_t p : pr[b]) all_cold &= seen[p] && cold[p];
      cold[b] = fn.blocks[b].cold || all_cold;
    }
  }
  std::vector<uint32_t> order;  // allocation positions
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
      if (!cold[b]) out.order.push_back(b);
    for (uint32_t b : order)
      if (cold[b]) out.order.push_back(b);
  }

  // Predecessors and loop depth (natural loops of back edges).
  std::vector<std::vector<uint32_t>> preds(nb);
  for (uint32_t b : order) {
    Function::Edge e[2];
    const int ns = fn.succs(fn.insts[fn.blocks[b].insts.back()], e);
    for (int k = 0; k < ns; ++k) preds[e[k].block].push_back(b);
  }
  std::vector<int> depth(nb, 0);
  {
    auto dominates = [&](uint32_t a, uint32_t b) {
      while (true) {
        if (a == b) return true;
        if (idom[b] == b || idom[b] == kNone) return false;
        b = idom[b];
      }
    };
    std::vector<uint32_t> stack;
    std::vector<uint32_t> mark(nb, kNone);
    uint32_t loop_id = 0;
    for (uint32_t u : order) {
      Function::Edge e[2];
      const int ns = fn.succs(fn.insts[fn.blocks[u].insts.back()], e);
      for (int k = 0; k < ns; ++k) {
        const uint32_t h = e[k].block;
        if (!dominates(h, u)) continue;
        ++loop_id;
        mark[h] = loop_id;
        ++depth[h];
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

  // Liveness (backward dataflow over the layout).
  Bits live_in;
  live_in.init(nb, nv);
  const size_t W = live_in.words;
  std::vector<uint64_t> cur(W);
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t oi = order.size(); oi-- > 0;) {
      const uint32_t b = order[oi];
      const BlockData& bd = fn.blocks[b];
      std::fill(cur.begin(), cur.end(), 0);
      Function::Edge e[2];
      const int ns = fn.succs(fn.insts[bd.insts.back()], e);
      for (int k = 0; k < ns; ++k) {
        const uint64_t* s = live_in.row(e[k].block);
        for (size_t i = 0; i < W; ++i) cur[i] |= s[i];
      }
      for (size_t ii = bd.insts.size(); ii-- > 0;) {
        const uint32_t id = bd.insts[ii];
        bclr(cur.data(), id);
        for_each_reg_operand(fn, fn.insts[id], ri,
                             [&](uint32_t u) { bset(cur.data(), u); });
      }
      for (uint32_t p : bd.params) bclr(cur.data(), p);
      uint64_t* li = live_in.row(b);
      if (!std::equal(cur.begin(), cur.end(), li)) {
        std::copy(cur.begin(), cur.end(), li);
        changed = true;
      }
    }
  }

  // Intervals and spill weights.
  std::vector<int32_t> start(nv, -1), end(nv, -1);
  std::vector<double> weight(nv, 0.0);
  auto freq = [&](uint32_t b) {
    double f = cold[b] ? 1.0 / 64 : 1.0;
    for (int i = 0; i < depth[b] && i < 6; ++i) f *= 8.0;
    return f;
  };
  for (uint32_t b : order) {
    const BlockData& bd = fn.blocks[b];
    const double f = freq(b);
    for (uint32_t p : bd.params) {
      start[p] = end[p] = ipos[p];
      weight[p] += f;
    }
    for (uint32_t id : bd.insts) {
      const Inst& in = fn.insts[id];
      if (in.type != Type::Void && in.op != Op::Store) {
        start[id] = end[id] = ipos[id];
        weight[id] += f;
      }
      for_each_reg_operand(fn, in, ri, [&](uint32_t u) {
        end[u] = std::max(end[u], ipos[id]);
        weight[u] += f;
      });
    }
  }
  std::vector<uint8_t> used(nv, 0);
  for (uint32_t b : order)
    for (uint32_t id : fn.blocks[b].insts)
      for_each_reg_operand(fn, fn.insts[id], ri,
                           [&](uint32_t u) { used[u] = 1; });
  for (uint32_t b : order) {
    const uint64_t* li = live_in.row(b);
    // live-out = union of successors' live-in
    std::fill(cur.begin(), cur.end(), 0);
    Function::Edge e[2];
    const int ns = fn.succs(fn.insts[fn.blocks[b].insts.back()], e);
    for (int k = 0; k < ns; ++k) {
      const uint64_t* s = live_in.row(e[k].block);
      for (size_t i = 0; i < W; ++i) cur[i] |= s[i];
    }
    for (size_t i = 0; i < W; ++i) {
      for (uint64_t m = li[i]; m; m &= m - 1) {
        const uint32_t v = (uint32_t)(i * 64 + __builtin_ctzll(m));
        end[v] = std::max(end[v], bstart[b]);
      }
      for (uint64_t m = cur[i]; m; m &= m - 1) {
        const uint32_t v = (uint32_t)(i * 64 + __builtin_ctzll(m));
        end[v] = std::max(end[v], bend[b]);
      }
    }
  }

  // Calls.
  std::vector<int32_t> call_pos;
  std::vector<uint32_t> call_id;
  // save_cost[k]: what saving a value around calls [0, k) costs (a store
  // and a load per call, weighted by how often the call runs).
  std::vector<double> save_cost{0.0};
  for (uint32_t b : order)
    for (uint32_t id : fn.blocks[b].insts)
      if (fn.insts[id].op == Op::Call) {
        call_pos.push_back(ipos[id]);
        call_id.push_back(id);
        save_cost.push_back(save_cost.back() + 2 * freq(b));
      }
  auto crosses = [&](uint32_t v) {
    auto it = std::upper_bound(call_pos.begin(), call_pos.end(), start[v]);
    return it != call_pos.end() && *it < end[v];
  };
  // What saving v around the calls inside its interval costs.
  auto saves_cost = [&](uint32_t v) {
    const size_t a =
        (size_t)(std::upper_bound(call_pos.begin(), call_pos.end(), start[v]) -
                 call_pos.begin());
    const size_t z =
        (size_t)(std::lower_bound(call_pos.begin(), call_pos.end(), end[v]) -
                 call_pos.begin());
    return z > a ? save_cost[z] - save_cost[a] : 0.0;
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
  std::stable_sort(ivs.begin(), ivs.end(),
                   [&](uint32_t a, uint32_t b) { return start[a] < start[b]; });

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
  // Constants that a move can build in its destination register alone.
  auto remat = [&](uint32_t v) {
    if (!fn.is_const(v)) return false;
    if (fn.insts[v].op != Op::ConstF64 || ri.any_f64_imm) return true;
    const uint64_t bits = fn.const_bits(v);
    return bits == 0 || fmov_imm8(bits);
  };

  // Callee-saved registers go first to the values that cross calls, in
  // order of what they save: without one, a value costs the cheaper of
  // saving it around each call and keeping it in its stack slot. Taken in
  // start order, they would go to whichever values start first, so that a
  // value crossing one cold call could take the register that a hot
  // loop's values need. A reservation is a preference: the scan below
  // keeps other values off a reserved register while its interval runs.
  struct Resv {
    int32_t end;
    uint32_t v;
  };
  std::vector<std::map<int32_t, Resv>> resv(64);  // [cls * 32 + reg]
  std::vector<int8_t> pre(nv, -1);
  // Whether a reservation of (cls, r) other than v's overlaps v.
  auto reserved = [&](int cls, int r, uint32_t v) {
    const std::map<int32_t, Resv>& m = resv[(size_t)(cls * 32 + r)];
    auto it = m.lower_bound(end[v]);
    if (it == m.begin()) return false;
    --it;
    return it->second.v != v && it->second.end > start[v];
  };
  if (!call_pos.empty()) {
    std::vector<std::pair<double, uint32_t>> cand;
    for (uint32_t v : ivs)
      if (crosses(v) && !remat(v))
        cand.push_back({-std::min(saves_cost(v), weight[v]), v});
    std::stable_sort(
        cand.begin(), cand.end(),
        [](const std::pair<double, uint32_t>& a,
           const std::pair<double, uint32_t>& b) { return a.first < b.first; });
    for (const auto& c : cand) {
      const uint32_t v = c.second;
      if (stress && rnd(2) == 0) continue;
      const int cls = reg_class(fn.insts[v].type);
      for (int i = 0; i < ri.norder[cls]; ++i) {
        const int r = ri.order[cls][i];
        if (!preserves(cls, r, v) || reserved(cls, r, v)) continue;
        resv[(size_t)(cls * 32 + r)][start[v]] = Resv{end[v], v};
        pre[v] = (int8_t)r;
        break;
      }
    }
  }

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

    const int cls = reg_class(fn.insts[v].type);
    const bool cx = crosses(v);
    // Hints in order of preference.
    int hints[4];
    int nh = 0;
    {
      const Inst& in = fn.insts[v];
      if (in.op == Op::Param) {
        for (uint32_t p : preds[in.a]) {
          Function::Edge e[2];
          const int ns = fn.succs(fn.insts[fn.blocks[p].insts.back()], e);
          for (int k = 0; k < ns; ++k)
            if (e[k].block == in.a) {
              const Loc& l = out.loc[e[k].args[in.b]];
              if (l.kind == Loc::Reg && nh < 4) hints[nh++] = l.reg;
            }
        }
      } else if (in.op != Op::Call && in.op != Op::Load && in.op != Op::Store &&
                 in.a != kNone && in.a < nv &&
                 !(in.op == Op::Alloca || fn.is_const(v)) &&
                 end[in.a] == start[v] && out.loc[in.a].kind == Loc::Reg &&
                 reg_class(fn.insts[in.a].type) == cls) {
        hints[nh++] = out.loc[in.a].reg;
      }
      if (flows_to[v] != kNone && out.loc[flows_to[v]].kind == Loc::Reg &&
          nh < 4)
        hints[nh++] = out.loc[flows_to[v]].reg;
      if (abi_hint[v] >= 0 && nh < 4) hints[nh++] = abi_hint[v];
      if (stress && nh > 0) {
        if (rnd(3) == 0)
          nh = 0;
        else
          std::rotate(hints, hints + rnd((uint32_t)nh), hints + nh);
      }
    }
    int pick = -1;
    auto try_reg = [&](int r, bool want_preserved) {
      if (owner[cls][r] != kNone || reserved(cls, r, v)) return false;
      if (want_preserved && !preserves(cls, r, v)) return false;
      pick = r;
      return true;
    };
    if (pre[v] >= 0) try_reg(pre[v], true);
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
    if (pick >= 0 && cx && !preserves(cls, pick, v) &&
        (stress ? rnd(2) == 0 : remat(v) || saves_cost(v) > weight[v])) {
      // Saving v around each call costs more than keeping it in its stack
      // slot, where each use loads it (or than building the constant at
      // each use).
      spilled[v] = 1;
      continue;
    }
    if (pick < 0) {
      // Spill the cheapest of the active intervals of this class and v.
      uint32_t victim = v;
      double best = spill_weight(v);
      for (uint32_t a : active) {
        if (reg_class(fn.insts[a].type) != cls) continue;
        const double sw = spill_weight(a);
        if (sw < best) {
          best = sw;
          victim = a;
        }
      }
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
    if (spilled[v] && remat(v)) {
      spilled[v] = 0;
      out.loc[v] = Loc::imm(v);
    }

  // Frame: spill slots, save slots, allocas.
  // 64-bit arithmetic: the total is checked against kMaxFrame below.
  int64_t off = base;
  auto slot = [&](int64_t bytes, int64_t align) {
    off = (off + align - 1) / align * align;
    const int64_t o = off;
    off += bytes;
    return (int32_t)(o < kMaxFrame ? o : 0);
  };
  // A spilled or saved value needs its slot only within its interval (the
  // same intervals that let two values share a register), so slots are
  // reused once their value is dead: a large function keeps a small frame.
  {
    std::vector<uint32_t> want;
    for (uint32_t v = 0; v < nv; ++v)
      if (spilled[v] || needs_save[v]) want.push_back(v);
    std::stable_sort(want.begin(), want.end(), [&](uint32_t a, uint32_t b) {
      return start[a] < start[b];
    });
    using Busy = std::pair<int32_t, uint32_t>;  // (end, value)
    std::priority_queue<Busy, std::vector<Busy>, std::greater<Busy>> busy;
    std::map<int, std::vector<int32_t>> free_slots;  // by size
    std::vector<int32_t> at(nv, 0);
    for (uint32_t v : want) {
      const int bytes = value_bytes(fn.insts[v].type, ri);
      while (!busy.empty() && busy.top().first < start[v]) {
        const uint32_t u = busy.top().second;
        free_slots[value_bytes(fn.insts[u].type, ri)].push_back(at[u]);
        busy.pop();
      }
      std::vector<int32_t>& fs = free_slots[bytes];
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
      } else {
        out.save_slot[v] = at[v];
      }
    }
  }
  // Allocas last, so that large ones leave spill offsets small.
  for (uint32_t v = 0; v < nv; ++v)
    if (fn.insts[v].op == Op::Alloca && def_block[v] != kNone)
      out.alloca_off[v] = slot((int)fn.insts[v].a, (int)fn.insts[v].b);
  if (off > kMaxFrame) {
    if (err) *err = "stack frame larger than 1 GiB";
    return false;
  }
  out.frame_bytes = (int32_t)(off - base);

  for (uint32_t v = 0; v < nv; ++v) {
    if (!needs_save[v]) continue;
    auto it = std::upper_bound(call_pos.begin(), call_pos.end(), start[v]);
    for (; it != call_pos.end() && *it < end[v]; ++it)
      out.call_saves[call_id[(size_t)(it - call_pos.begin())]].push_back(v);
  }
  return true;
}

}  // namespace microjit
