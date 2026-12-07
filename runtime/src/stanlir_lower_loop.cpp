// StructuredLoop -> StanLIR lowering, the data-only table pass, and the
// OP_LOOP engine. See stanlir_lower_loop.hpp for the design.
#include <stanli/stanlir_lower_loop.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace stanli {
namespace ir {
namespace {

using Node = StructuredLoop::Node;
using GOp = stanli::Op;  // an op of the loop body graph

// ---------------------------------------------------------------------------
// Slot sets

class SlotSet {
 public:
  SlotSet() = default;
  explicit SlotSet(size_t n) : w_((n + 63) / 64, 0) {}
  bool has(int s) const { return (w_[(size_t)s >> 6] >> (s & 63)) & 1u; }
  void set(int s) { w_[(size_t)s >> 6] |= uint64_t{1} << (s & 63); }
  void reset(int s) { w_[(size_t)s >> 6] &= ~(uint64_t{1} << (s & 63)); }
  void assign(int s, bool v) { v ? set(s) : reset(s); }
  void unite(const SlotSet& o) {
    for (size_t k = 0; k < w_.size(); ++k) w_[k] |= o.w_[k];
  }
  void intersect(const SlotSet& o) {
    for (size_t k = 0; k < w_.size(); ++k) w_[k] &= o.w_[k];
  }
  bool operator==(const SlotSet& o) const { return w_ == o.w_; }
  bool operator!=(const SlotSet& o) const { return w_ != o.w_; }
  const std::vector<uint64_t>& words() const { return w_; }
  template <class F>
  void each(F&& f) const {
    for (size_t k = 0; k < w_.size(); ++k)
      for (uint64_t x = w_[k]; x; x &= x - 1)
        f((int)(k * 64 + (size_t)__builtin_ctzll(x)));
  }

 private:
  std::vector<uint64_t> w_;
};

bool is_loop(const Node& n) {
  return n.kind == Node::For || n.kind == Node::While;
}

Type slot_type(int64_t len) {
  return len == 1 ? Type::scalar() : Type::vec((int32_t)len);
}

// ---------------------------------------------------------------------------
// Static facts about a plan: node numbering, the slots each subtree reads
// and writes, where Break and Continue lead, and liveness.

struct PlanInfo {
  const StructuredLoop& p;
  int nslots, T, C, NS;
  bool compensated;
  std::unordered_map<const Node*, int> ids;
  std::vector<const Node*> nodes;  // pre-order
  std::vector<SlotSet> writes, uses;
  // The subtree may set the innermost enclosing loop's Break or Continue
  // flag (exits bound to a loop inside it do not count).
  std::vector<uint8_t> exits_brk, exits_cnt;
  // A loop with a Break or Continue bound to it.
  std::vector<uint8_t> loop_brk, loop_cnt;
  // Liveness: the slots live after each node, at each loop's head, where
  // the node's Break and Continue lead, and (a While) after its condition
  // block.
  std::vector<SlotSet> after, head, brk_live, cnt_live, cond_after;
  SlotSet entry_live;
  std::vector<int> import_of;  // per slot: the import that seeds it, or -1

  explicit PlanInfo(const StructuredLoop& plan)
      : p(plan),
        nslots((int)plan.body.slots.size()),
        T(nslots),
        C(nslots + 1),
        NS(nslots + 2),
        compensated(plan.has_target && plan.compensated_target) {
    number(p.root);
    const size_t n = nodes.size();
    writes.assign(n, SlotSet(NS));
    uses.assign(n, SlotSet(NS));
    exits_brk.assign(n, 0);
    exits_cnt.assign(n, 0);
    loop_brk.assign(n, 0);
    loop_cnt.assign(n, 0);
    after.assign(n, SlotSet(NS));
    head.assign(n, SlotSet(NS));
    brk_live.assign(n, SlotSet(NS));
    cnt_live.assign(n, SlotSet(NS));
    cond_after.assign(n, SlotSet(NS));
    facts(p.root);
    import_of.assign((size_t)nslots, -1);
    for (size_t k = 0; k < p.imports.size(); ++k)
      import_of[(size_t)p.imports[k].slot] = (int)k;
    SlotSet out(NS);
    for (int s : p.outputs) out.set(s);
    if (p.has_target) out.set(T);
    if (compensated) out.set(C);
    entry_live = live_in(p.root, out, nullptr, nullptr);
  }

  int id(const Node& n) const { return ids.at(&n); }
  // The slots that a node writes and that are live where it can lead: after
  // it, and where its Break and Continue lead.
  SlotSet escapes(const Node& n) const {
    const size_t k = (size_t)id(n);
    SlotSet live = after[k];
    if (exits_brk[k]) live.unite(brk_live[k]);
    if (exits_cnt[k]) live.unite(cnt_live[k]);
    live.intersect(writes[k]);
    return live;
  }
  int64_t len(int s) const {
    if (s == T) return 1;
    if (s == C) return 9;
    return p.body.slots[(size_t)s].len;
  }

  void number(const Node& n) {
    ids.emplace(&n, (int)nodes.size());
    nodes.push_back(&n);
    for (const Node& c : n.children) number(c);
  }

  void facts(const Node& n) {
    const int k = id(n);
    SlotSet& w = writes[(size_t)k];
    SlotSet& u = uses[(size_t)k];
    for (const Node& c : n.children) {
      facts(c);
      const int ck = id(c);
      w.unite(writes[(size_t)ck]);
      u.unite(uses[(size_t)ck]);
      if (!is_loop(n)) {
        exits_brk[(size_t)k] |= exits_brk[(size_t)ck];
        exits_cnt[(size_t)k] |= exits_cnt[(size_t)ck];
      } else {
        loop_brk[(size_t)k] |= exits_brk[(size_t)ck];
        loop_cnt[(size_t)k] |= exits_cnt[(size_t)ck];
      }
    }
    switch (n.kind) {
      case Node::KernelCall: {
        const GOp& op = p.body.ops[(size_t)n.op];
        for (int j = 0; j < op.n_in; ++j) u.set(op.in[j]);
        if (n.storage == Node::InPlace) {
          w.set(op.in[0]);
        } else {
          w.set(op.out);
          if (op.out2 >= 0) w.set(op.out2);
        }
        break;
      }
      case Node::Alias:
        // An alias of a slot to itself leaves its value as it was.
        if (n.dst == n.src) break;
        w.set(n.dst);
        u.set(n.src);
        break;
      case Node::Target:
        u.set(n.src);
        u.set(T);
        w.set(T);
        if (compensated) {
          u.set(C);
          w.set(C);
        }
        break;
      case Node::If:
      case Node::While:
        u.set(n.condition);
        break;
      case Node::For:
        u.set(n.lower);
        u.set(n.upper);
        w.set(n.iterator);
        break;
      case Node::Break:
        exits_brk[(size_t)k] = 1;
        break;
      case Node::Continue:
        exits_cnt[(size_t)k] = 1;
        break;
      case Node::Sequence:
        break;
    }
  }

  // The slots live before `n`, given those live after it. `exit` and
  // `cont` are the live sets where the innermost loop's Break and Continue
  // lead. Records after[] and head[] of every node it visits; the last
  // visit of a node is the converged one.
  SlotSet live_in(const Node& n, const SlotSet& out, const SlotSet* exit,
                  const SlotSet* cont) {
    const int k = id(n);
    after[(size_t)k] = out;
    if (exit) brk_live[(size_t)k] = *exit;
    if (cont) cnt_live[(size_t)k] = *cont;
    switch (n.kind) {
      case Node::Sequence: {
        SlotSet cur = out;
        for (size_t i = n.children.size(); i-- > 0;)
          cur = live_in(n.children[i], cur, exit, cont);
        return cur;
      }
      case Node::KernelCall: {
        const GOp& op = p.body.ops[(size_t)n.op];
        SlotSet r = out;
        if (n.storage != Node::InPlace) {
          r.reset(op.out);
          if (op.out2 >= 0) r.reset(op.out2);
        }
        for (int j = 0; j < op.n_in; ++j) r.set(op.in[j]);
        return r;
      }
      case Node::Alias: {
        SlotSet r = out;
        r.reset(n.dst);
        r.set(n.src);
        return r;
      }
      case Node::Target: {
        SlotSet r = out;
        r.set(n.src);
        r.set(T);
        if (compensated) r.set(C);
        return r;
      }
      case Node::If: {
        SlotSet r = live_in(n.children[0], out, exit, cont);
        r.unite(live_in(n.children[1], out, exit, cont));
        r.set(n.condition);
        return r;
      }
      case Node::For: {
        SlotSet h = out;
        for (;;) {
          SlotSet body = live_in(n.children[0], h, &out, &h);
          body.reset(n.iterator);
          SlotSet next = out;
          next.unite(body);
          if (next == h) break;
          h = next;
        }
        head[(size_t)k] = h;
        h.set(n.lower);
        h.set(n.upper);
        return h;
      }
      case Node::While: {
        SlotSet h(NS);
        for (;;) {
          SlotSet after_cond = live_in(n.children[1], h, &out, &h);
          after_cond.unite(out);
          after_cond.set(n.condition);
          cond_after[(size_t)k] = after_cond;
          SlotSet next = live_in(n.children[0], after_cond, &out, &after_cond);
          if (next == h) break;
          h = next;
        }
        head[(size_t)k] = h;
        return h;
      }
      case Node::Break:
        if (!exit) throw std::logic_error("structured loop unbound break");
        return *exit;
      case Node::Continue:
        if (!cont) throw std::logic_error("structured loop unbound continue");
        return *cont;
    }
    throw std::logic_error("invalid structured node");
  }
};

// ---------------------------------------------------------------------------
// The data-only table analysis.
//
// A slot is data-only (D) at a point when its value there depends only on
// fills, data-only imports and iterators of loops with data-only bounds,
// under control that depends on them alone. A kernel call whose inputs are
// all data-only is computed ahead and its outputs are virtual (V): the
// lowered program has no value for them until a read materializes one from
// the table. Every materialization is an event at a fixed program point; the
// probe records the value at each event visit and the program reads them
// back in the same order. A loop with a Break or Continue, and a branch or
// loop whose control is not data-only (for a While, its guard), are opaque:
// they run as written, after materializing every virtual slot that they
// read or write.

// A recorded value: a slot's value, or (node >= 0) the cell that a split
// index call at that node selects.
struct Event {
  int slot = -1;
  int32_t id = -1;
  int node = -1;
};

struct Ann {
  bool data_only = false;  // KernelCall: computed ahead
  // KernelCall: a one-cell dynamic index read or update whose selectors are
  // data-only. The table holds the cell; the call becomes Extract or Insert.
  bool split = false;
  bool table = false;   // If/For: lowered with tables inside
  bool runtime = true;  // has work at run time
  bool inner_events = false;
  bool alias_virtual = false;
  std::vector<Event> pre;  // before the node
  std::vector<Event> arm_end[2], loop_entry, loop_end;
  // The states of written slots after an If's join and at a For's head.
  SlotSet join_D, join_V, head_D, head_V;
};

struct Analysis {
  std::vector<Ann> ann;
  std::vector<Event> final_events;
  std::vector<int64_t> event_len;
  int64_t data_only_calls = 0;
  // Per node: a For that runs only its busy trips (see Recorder).
  std::vector<uint8_t> compact;
};

// The right-hand side input of an update, or -1 for a read.
int index_update_rhs(const GOp& op) {
  if (op.opcode != OP_SET_INDEX_DYNAMIC) return -1;
  const auto& spec = *static_cast<const DynamicIndexSpec*>(op.udata);
  const int rhs = spec.input_count == 0 ? 2 : spec.rhs_input;
  return rhs > 0 && rhs < op.n_in ? rhs : -1;
}
// A canonical one-cell dynamic index read or update with a static
// selection: the cell depends only on the selectors.
bool single_cell_index(const PlanInfo& I, const Node& n) {
  const GOp& op = I.p.body.ops[(size_t)n.op];
  if (op.opcode != OP_INDEX_DYNAMIC && op.opcode != OP_SET_INDEX_DYNAMIC)
    return false;
  const Kernel* reg = find_kernel(op.opcode);
  if (!reg || n.forward != reg->forward || n.backward != reg->backward ||
      op.dyn_lengths || op.out2 >= 0 || !op.udata || op.n_in < 2)
    return false;
  const auto& spec = *static_cast<const DynamicIndexSpec*>(op.udata);
  if (!index_selection_static(spec) || spec.selected_size != 1) return false;
  if (op.opcode == OP_INDEX_DYNAMIC)
    return n.storage != Node::InPlace && I.len(op.out) == 1;
  const int rhs = index_update_rhs(op);
  const int base_len = (int)I.len(op.in[0]);
  return rhs > 0 && I.len(op.in[rhs]) == 1 &&
         (n.storage == Node::InPlace || I.len(op.out) == base_len);
}

class TableAnalyzer {
 public:
  TableAnalyzer(PlanInfo& info, Analysis& a) : I(info), A(a) {}

  void run() {
    A.ann.assign(I.nodes.size(), Ann{});
    cache_.assign(I.nodes.size(), {});
    rel_.assign(I.nodes.size(), {});
    St s{SlotSet(I.NS), SlotSet(I.NS)};
    for (int x = 0; x < I.nslots; ++x) s.D.set(x);
    for (const auto& in : I.p.imports)
      if (!in.data_only) s.D.reset(in.slot);
    visit(I.p.root, s, true);
    cache_.clear();
    rel_.clear();
    for (int x : I.p.outputs) mat(A.final_events, s, x);
    int32_t next = 0;
    auto number = [&](std::vector<Event>& evs) {
      for (Event& e : evs) {
        e.id = next++;
        A.event_len.push_back(e.node >= 0 ? 1 : I.len(e.slot));
      }
    };
    for (size_t k = 0; k < A.ann.size(); ++k) {
      Ann& a = A.ann[k];
      number(a.pre);
      number(a.loop_entry);
      number(a.arm_end[0]);
      number(a.arm_end[1]);
      number(a.loop_end);
      const Node& n = *I.nodes[k];
      if (n.kind == Node::KernelCall && a.data_only) ++A.data_only_calls;
    }
    number(A.final_events);
    inner(I.p.root);
  }
  // Recomputes inner_events once compacted loops are known: a compacted
  // loop reads its trips from the table.
  void mark_inner() { inner(I.p.root); }

 private:
  struct St {
    SlotSet D, V;
  };

  bool pure(const Node& n) const {
    const GOp& op = I.p.body.ops[(size_t)n.op];
    return !is_effectful_op(op.opcode) && n.forward != nullptr;
  }

  bool splittable(const Node& n) const { return single_cell_index(I, n); }
  static int update_rhs(const GOp& op) { return index_update_rhs(op); }

  static void mat(std::vector<Event>& evs, St& s, int x) {
    if (!s.V.has(x)) return;
    evs.push_back(Event{x, -1});
    s.V.reset(x);
  }

  bool compacted(const Node& n) const {
    return !A.compact.empty() && A.compact[(size_t)I.id(n)];
  }
  // Whether events lie inside the node's regions.
  bool inner(const Node& n) {
    Ann& a = A.ann[(size_t)I.id(n)];
    bool any = !a.arm_end[0].empty() || !a.arm_end[1].empty() ||
               !a.loop_end.empty() || compacted(n);
    for (const Node& c : n.children) {
      const Ann& ca = A.ann[(size_t)I.id(c)];
      any |= !ca.pre.empty() || !ca.loop_entry.empty() || compacted(c);
      any |= inner(c);
    }
    a.inner_events = any;
    return any;
  }

  void opaque(const Node& n, Ann& a, St& s, bool annotate) {
    const int k = I.id(n);
    // A cached visit with another state may have annotated the subtree.
    if (annotate)
      for (const Node& c : n.children) clear(c);
    a.table = false;
    a.runtime = true;
    a.pre.clear();
    SlotSet need = I.writes[(size_t)k];
    need.intersect(I.after[(size_t)k]);
    need.unite(I.uses[(size_t)k]);
    need.each([&](int x) { mat(a.pre, s, x); });
    I.writes[(size_t)k].each([&](int x) {
      s.D.reset(x);
      s.V.reset(x);
    });
  }

  // Resets the annotations of a subtree that runs opaque.
  void clear(const Node& n) {
    A.ann[(size_t)I.id(n)] = Ann{};
    for (const Node& c : n.children) clear(c);
  }

  // Visits n with state s; returns whether n has work at run time. A
  // branch or loop finds its fixed points with visits that only compute
  // states (`annotate` false), which a per-node cache keyed by the input
  // state answers when they repeat; then, if `annotate`, it visits its
  // children once more to annotate them. Every node is annotated once, and
  // the annotation of a node is that of its last annotated visit.
  bool visit(const Node& n, St& s, bool annotate) {
    const int k = I.id(n);
    Ann& a = A.ann[(size_t)k];
    const bool control =
        n.kind == Node::If || n.kind == Node::For || n.kind == Node::While;
    std::vector<uint64_t> key;
    if (control) {
      key = pack(k, s);
      if (!annotate) {
        auto it = cache_[(size_t)k].find(key);
        if (it != cache_[(size_t)k].end()) {
          unpack(k, it->second.out, s);
          return it->second.runtime;
        }
      }
    }
    bool rt = true;
    switch (n.kind) {
      case Node::Sequence: {
        a.pre.clear();
        rt = false;
        for (const Node& c : n.children) rt |= visit(c, s, annotate);
        a.runtime = rt;
        return rt;
      }
      case Node::KernelCall: {
        const GOp& op = I.p.body.ops[(size_t)n.op];
        bool d = pure(n);
        for (int j = 0; j < op.n_in && d; ++j) d = s.D.has(op.in[j]);
        a.split = false;
        if (!d && splittable(n)) {
          const int rhs = update_rhs(op);
          bool sel = true;
          for (int j = 1; j < op.n_in && sel; ++j)
            if (j != rhs) sel = s.D.has(op.in[j]);
          a.split = sel;
        }
        a.data_only = d;
        a.pre.clear();
        if (a.split) {
          // The base and the right-hand side, then the selected cell.
          mat(a.pre, s, op.in[0]);
          const int rhs = update_rhs(op);
          if (rhs > 0) mat(a.pre, s, op.in[rhs]);
          a.pre.push_back(Event{-1, -1, k});
        } else if (!d) {
          for (int j = 0; j < op.n_in; ++j) mat(a.pre, s, op.in[j]);
        }
        auto def = [&](int x) {
          s.D.assign(x, d);
          s.V.assign(x, d);
        };
        if (n.storage == Node::InPlace) {
          def(op.in[0]);
        } else {
          def(op.out);
          if (op.out2 >= 0) def(op.out2);
        }
        a.runtime = !d;
        return a.runtime;
      }
      case Node::Alias: {
        a.pre.clear();
        if (n.dst == n.src) {
          a.runtime = false;
          return false;
        }
        const bool d = s.D.has(n.src);
        s.D.assign(n.dst, d);
        s.V.assign(n.dst, d);
        a.alias_virtual = d;
        a.runtime = !d;
        return a.runtime;
      }
      case Node::Target:
        a.pre.clear();
        mat(a.pre, s, n.src);
        a.runtime = true;
        return true;
      case Node::If:
        rt = visit_if(n, a, s, annotate);
        break;
      case Node::For:
        rt = visit_for(n, a, s, annotate);
        break;
      case Node::While:
        rt = visit_while(n, a, s, annotate);
        break;
      case Node::Break:
      case Node::Continue:
        throw std::logic_error("StanLIR loop: exit outside an opaque loop");
    }
    cache_[(size_t)k][key] = Result{pack(k, s), rt};
    return rt;
  }

  // A visit reads and changes only the states of the slots that its
  // subtree uses or writes; the cache keeps those, two bits a slot.
  const std::vector<int>& relevant(int k) {
    std::vector<int>& r = rel_[(size_t)k];
    if (r.empty()) {
      SlotSet x = I.uses[(size_t)k];
      x.unite(I.writes[(size_t)k]);
      x.each([&](int s) { r.push_back(s); });
      if (r.empty()) r.push_back(0);
    }
    return r;
  }
  std::vector<uint64_t> pack(int k, const St& s) {
    const std::vector<int>& r = relevant(k);
    std::vector<uint64_t> out((2 * r.size() + 63) / 64, 0);
    for (size_t i = 0; i < r.size(); ++i) {
      if (s.D.has(r[i])) out[(2 * i) >> 6] |= uint64_t{1} << ((2 * i) & 63);
      if (s.V.has(r[i]))
        out[(2 * i + 1) >> 6] |= uint64_t{1} << ((2 * i + 1) & 63);
    }
    return out;
  }
  void unpack(int k, const std::vector<uint64_t>& bits, St& s) {
    const std::vector<int>& r = relevant(k);
    for (size_t i = 0; i < r.size(); ++i) {
      s.D.assign(r[i], (bits[(2 * i) >> 6] >> ((2 * i) & 63)) & 1);
      s.V.assign(r[i], (bits[(2 * i + 1) >> 6] >> ((2 * i + 1) & 63)) & 1);
    }
  }

  bool visit_if(const Node& n, Ann& a, St& s, bool annotate) {
    if (!s.D.has(n.condition)) {
      opaque(n, a, s, annotate);
      return true;
    }
    const int k = I.id(n);
    SlotSet w = I.writes[(size_t)I.id(n.children[0])];
    w.unite(I.writes[(size_t)I.id(n.children[1])]);
    const SlotSet& live = I.after[(size_t)k];
    // One visit of the branch for a guess of whether it has work at run
    // time; returns the answer.
    auto pass = [&](bool runtime, bool ann, St& out) {
      St e = out;
      a.table = true;
      a.pre.clear();
      if (runtime) mat(a.pre, e, n.condition);
      St s1 = e, s2 = e;
      const bool r1 = visit(n.children[0], s1, ann);
      const bool r2 = visit(n.children[1], s2, ann);
      a.arm_end[0].clear();
      a.arm_end[1].clear();
      a.join_D = SlotSet(I.NS);
      a.join_V = SlotSet(I.NS);
      w.each([&](int x) {
        const bool d = s1.D.has(x) && s2.D.has(x);
        bool v = false;
        if (live.has(x) && (s1.V.has(x) || s2.V.has(x))) {
          if (d) {
            v = true;
          } else {
            if (s1.V.has(x)) a.arm_end[0].push_back(Event{x, -1});
            if (s2.V.has(x)) a.arm_end[1].push_back(Event{x, -1});
          }
        }
        e.D.assign(x, d);
        e.V.assign(x, v);
        a.join_D.assign(x, d);
        a.join_V.assign(x, v);
      });
      out = e;
      return runtime || r1 || r2 || !a.arm_end[0].empty() ||
             !a.arm_end[1].empty();
    };
    return settle(a, s, annotate, pass);
  }

  // Runs pass(runtime, annotate, state) until its answer agrees with its
  // guess, then once more to annotate the children.
  template <class Pass>
  bool settle(Ann& a, St& s, bool annotate, Pass&& pass) {
    bool runtime = false;
    St out;
    for (;;) {
      out = s;
      const bool rt = pass(runtime, false, out);
      if (rt == runtime) break;
      runtime = true;
    }
    if (annotate) {
      out = s;
      pass(runtime, true, out);
    }
    a.runtime = runtime;
    s = out;
    return runtime;
  }

  bool visit_for(const Node& n, Ann& a, St& s, bool annotate) {
    const int k = I.id(n);
    if (!s.D.has(n.lower) || !s.D.has(n.upper) || I.loop_brk[(size_t)k] ||
        I.loop_cnt[(size_t)k]) {
      opaque(n, a, s, annotate);
      return true;
    }
    const SlotSet& w = I.writes[(size_t)k];
    const SlotSet& hl = I.head[(size_t)k];
    auto pass = [&](bool runtime, bool ann, St& out) {
      St e = out;
      a.table = true;
      a.pre.clear();
      if (runtime) {
        mat(a.pre, e, n.lower);
        mat(a.pre, e, n.upper);
      }
      St h = e;
      St b;
      bool body_rt = false;
      for (;;) {
        b = h;
        b.D.set(n.iterator);
        b.V.assign(n.iterator, !runtime);
        body_rt = visit(n.children[0], b, false);
        St next = e;
        w.each([&](int x) {
          const bool d = e.D.has(x) && b.D.has(x);
          bool v = false;
          if (hl.has(x) && (e.V.has(x) || b.V.has(x)) && d) v = true;
          next.D.assign(x, d);
          next.V.assign(x, v);
        });
        if (next.D == h.D && next.V == h.V) break;
        h = next;
      }
      if (ann) {
        b = h;
        b.D.set(n.iterator);
        b.V.assign(n.iterator, !runtime);
        visit(n.children[0], b, true);
      }
      a.loop_entry.clear();
      a.loop_end.clear();
      w.each([&](int x) {
        if (!hl.has(x) || h.V.has(x)) return;
        if (e.V.has(x)) a.loop_entry.push_back(Event{x, -1});
        if (b.V.has(x)) a.loop_end.push_back(Event{x, -1});
      });
      a.head_D = h.D;
      a.head_V = h.V;
      out = h;
      return runtime || body_rt || !a.loop_entry.empty() || !a.loop_end.empty();
    };
    return settle(a, s, annotate, pass);
  }

  // A While whose condition is data-only, without Break or Continue, and
  // whose condition block has no work at run time: its trip count is data,
  // so the program runs it as a compacted For over the busy trips. join_D
  // holds the state after the last condition block.
  bool visit_while(const Node& n, Ann& a, St& s, bool annotate) {
    const int k = I.id(n);
    if (I.loop_brk[(size_t)k] || I.loop_cnt[(size_t)k]) {
      opaque(n, a, s, annotate);
      return true;
    }
    const Node& cond_block = n.children[0];
    const Node& body = n.children[1];
    const SlotSet& w = I.writes[(size_t)k];
    const SlotSet& hl = I.head[(size_t)k];
    // The fixed point does not depend on the guess: a While has no bounds
    // and no iterator.
    St e = s, h = s, c, b;
    bool cond_rt = false, body_rt = false;
    for (;;) {
      c = h;
      cond_rt = visit(cond_block, c, false);
      b = c;
      body_rt = visit(body, b, false);
      St next = e;
      w.each([&](int x) {
        const bool d = e.D.has(x) && b.D.has(x);
        bool v = false;
        if (hl.has(x) && (e.V.has(x) || b.V.has(x)) && d) v = true;
        next.D.assign(x, d);
        next.V.assign(x, v);
      });
      if (next.D == h.D && next.V == h.V) break;
      h = next;
    }
    if (!c.D.has(n.condition) || cond_rt) {
      opaque(n, a, s, annotate);
      return true;
    }
    if (annotate) {
      c = h;
      visit(cond_block, c, true);
      b = c;
      visit(body, b, true);
    }
    a.table = true;
    a.pre.clear();
    a.loop_entry.clear();
    a.loop_end.clear();
    w.each([&](int x) {
      if (!hl.has(x) || h.V.has(x)) return;
      if (e.V.has(x)) a.loop_entry.push_back(Event{x, -1});
      if (b.V.has(x)) a.loop_end.push_back(Event{x, -1});
    });
    a.head_D = h.D;
    a.head_V = h.V;
    a.join_D = c.D;
    a.runtime = body_rt || !a.loop_entry.empty() || !a.loop_end.empty();
    s = c;
    return a.runtime;
  }

  struct Result {
    std::vector<uint64_t> out;
    bool runtime = false;
  };
  std::vector<std::vector<int>> rel_;
  struct KeyHash {
    size_t operator()(const std::vector<uint64_t>& k) const {
      uint64_t h = 1469598103934665603ull;
      for (uint64_t w : k) h = (h ^ w) * 1099511628211ull;
      return (size_t)h;
    }
  };
  std::vector<std::unordered_map<std::vector<uint64_t>, Result, KeyHash>>
      cache_;

  PlanInfo& I;
  Analysis& A;
};

// ---------------------------------------------------------------------------
// Kernels of the lowered program

// Stan's for (i in lo:hi): finite integer bounds in int's range, read once.
void loop_bounds_forward(KernelCtx& c) {
  const double lo = c.in[0].data[0], hi = c.in[1].data[0];
  if (!std::isfinite(lo) || !std::isfinite(hi) || std::trunc(lo) != lo ||
      std::trunc(hi) != hi || lo < std::numeric_limits<int32_t>::min() ||
      hi < std::numeric_limits<int32_t>::min() ||
      lo > std::numeric_limits<int32_t>::max() ||
      hi > std::numeric_limits<int32_t>::max())
    throw std::logic_error("structured loop invalid integer bounds");
  c.out.data[0] = lo;
  c.out2.data[0] = hi;
}

// The state of CompensatedSum: four lane sums, four lane errors and the
// count. compensated_add is CompensatedSum::add and compensated_result its
// result(), bit for bit.
constexpr int64_t kCompensatedState = 9;
void compensated_add_forward(KernelCtx& c) {
  double* o = c.out.data;
  if (o != c.in[0].data) std::memcpy(o, c.in[0].data, 9 * sizeof(double));
  const double x = c.in[1].data[0];
  const int64_t n = (int64_t)o[8];
  const int j = (int)(n & 3);
  const double s = o[j] + x;
  const double x_part = s - o[j];
  o[4 + j] += (o[j] - (s - x_part)) + (x - x_part);
  o[j] = s;
  o[8] = (double)(n + 1);
}
double compensated_result(const double* st) {
  double sum[4] = {st[0], st[1], st[2], st[3]};
  double error[4] = {st[4], st[5], st[6], st[7]};
  for (int width = 4; width > 1; width /= 2) {
    for (int j = 0; j < width / 2; ++j) {
      const double s = sum[2 * j] + sum[2 * j + 1];
      const double b_part = s - sum[2 * j];
      const double e = (sum[2 * j] - (s - b_part)) + (sum[2 * j + 1] - b_part);
      sum[j] = s;
      error[j] = error[2 * j] + error[2 * j + 1] + e;
    }
  }
  return std::isfinite(sum[0]) ? sum[0] + error[0] : sum[0];
}

// The udata of the table site (STANLI_JIT_SITE_TABLE_READ), which
// generated code reads at these offsets.
struct TableRef {
  const double* data = nullptr;
  int64_t size = 0;
};
static_assert(offsetof(TableRef, data) == 0 && offsetof(TableRef, size) == 8 &&
                  sizeof(double*) == 8,
              "stanli_jit.h's table read layout");
void table_read_forward(KernelCtx& c) {
  const auto& t = *static_cast<const TableRef*>(c.udata);
  const double raw = c.in[0].data[0];
  // As in generated code: a cursor that is not a number of at least zero
  // fails, and a fraction truncates.
  if (!(raw >= 0) || raw >= 0x1p63 || (int64_t)raw > t.size - c.out.len)
    throw std::logic_error("StanLIR loop table read out of range");
  const int64_t at = (int64_t)raw;
  std::memcpy(c.out.data, t.data + at, (size_t)c.out.len * sizeof(double));
}

// The probe's record of event visits.
// The probe runs twice. The first run counts each event's visits and finds
// the events whose value is the same at every visit; the second keeps the
// values of the other events, in visit order.
//
// Both runs also follow the trips of each For that lowers with tables and
// has work at run time. A trip is idle when the program would do nothing in
// it but read the table: no run-time call, alias, target, opaque statement
// or materialization into a value that can leave the trip (`work` does not
// move). The first run counts a loop's idle trips; a loop with enough of
// them is compacted: the second run keeps, per visit of the loop, its count
// of busy trips, and per busy trip its iterator, and drops what an idle trip
// recorded. The program then runs only the busy trips.
// The second probe run's table, in chunks: it grows without copying, and
// take() moves it into one vector of the exact size, freeing each chunk
// once copied.
class ChunkedTable {
 public:
  int64_t size() const { return size_; }
  void push(const double* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
      if ((size_ & kMask) == 0 && (size_t)(size_ >> kShift) == chunks_.size())
        chunks_.emplace_back(new double[kChunk]);
      chunks_[(size_t)(size_ >> kShift)][size_ & kMask] = x[i];
      ++size_;
    }
  }
  void truncate(int64_t n) {
    size_ = n;
    // Keep one spare chunk: a loop rolls back and grows again.
    while (chunks_.size() > (size_t)((size_ + kMask) >> kShift) + 1)
      chunks_.pop_back();
  }
  void set(int64_t at, double v) {
    chunks_[(size_t)(at >> kShift)][at & kMask] = v;
  }
  std::vector<double> take() {
    std::vector<double> out((size_t)size_);
    for (int64_t at = 0; at < size_; at += kChunk) {
      const int64_t n = std::min<int64_t>(kChunk, size_ - at);
      std::memcpy(out.data() + at, chunks_[(size_t)(at >> kShift)].get(),
                  (size_t)n * sizeof(double));
      chunks_[(size_t)(at >> kShift)].reset();
    }
    chunks_.clear();
    size_ = 0;
    return out;
  }

 private:
  static constexpr int kShift = 20;
  static constexpr int64_t kChunk = int64_t{1} << kShift;
  static constexpr int64_t kMask = kChunk - 1;
  std::vector<std::unique_ptr<double[]>> chunks_;
  int64_t size_ = 0;
};

struct Recorder {
  struct Ev {
    int64_t visits = 0;
    int64_t visits2 = 0;  // second run
    bool constant = true;
    std::vector<double> first;
  };
  struct Loop {
    int64_t trips = 0, busy = 0;
    int64_t trips2 = 0, busy2 = 0;  // second run
  };
  std::vector<Ev> events;
  std::vector<uint8_t> event_work;  // per event: a visit is work
  std::vector<Loop> loops;          // per node
  std::vector<uint8_t> compact;     // second run: per node
  std::vector<uint8_t> keep;  // second run: per event, its values go in table
  ChunkedTable table;
  int64_t cap = 0;  // doubles
  bool overflow = false;
  int64_t work = 0;
  struct Trip {
    int64_t work = 0;
    int64_t at = 0;  // the table size before the trip (a compacted loop)
  };
  std::vector<Trip> trips;
  struct Visit {
    int64_t at = 0;  // the slot of the busy-trip count (a compacted loop)
    int64_t busy = 0;
  };
  std::vector<Visit> visits;

  bool second() const { return !keep.empty(); }
  bool compacted(int32_t node) const {
    return second() && compact[(size_t)node];
  }
  // Appends to the table; false once it is over the cap.
  bool put(const double* x, int64_t n) {
    if (overflow) return false;
    if (table.size() + n > cap) {
      overflow = true;
      return false;
    }
    table.push(x, n);
    return true;
  }

  void record(int32_t id, const double* x, int64_t n) {
    if (event_work[(size_t)id]) ++work;
    Ev& e = events[(size_t)id];
    if (second()) {
      ++e.visits2;
      if (keep[(size_t)id]) put(x, n);
      return;
    }
    if (e.visits == 0) {
      e.first.assign(x, x + n);
    } else if (e.constant &&
               std::memcmp(e.first.data(), x, (size_t)n * sizeof(double))) {
      e.constant = false;
    }
    ++e.visits;
  }
  void loop_begin(int32_t node) {
    Visit v;
    if (compacted(node)) {
      v.at = table.size();
      const double zero = 0.0;
      put(&zero, 1);
    }
    visits.push_back(v);
  }
  void trip_begin(int32_t node, double iterator, bool with_iterator) {
    trips.push_back(Trip{work, table.size()});
    if (compacted(node) && with_iterator) put(&iterator, 1);
  }
  void trip_end(int32_t node) {
    const Trip t = trips.back();
    trips.pop_back();
    const bool busy = work != t.work;
    Loop& l = loops[(size_t)node];
    if (second()) {
      ++l.trips2;
      l.busy2 += busy;
    } else {
      ++l.trips;
      l.busy += busy;
    }
    if (busy) {
      ++visits.back().busy;
    } else if (compacted(node) && !overflow) {
      table.truncate(t.at);
    }
  }
  void loop_end(int32_t node) {
    const Visit v = visits.back();
    visits.pop_back();
    if (compacted(node) && !overflow) table.set(v.at, (double)v.busy);
  }
};
void probe_record_forward(KernelCtx& c) {
  auto* r = const_cast<Recorder*>(static_cast<const Recorder*>(c.udata));
  r->record(c.idata[0], c.in[0].data, c.in[0].len);
  c.out.data[0] = 0.0;
}
// idata: {what, node}. what: 0 work, 1 loop begin, 2 trip begin (in[0] is
// the iterator), 3 trip end, 4 loop end, 5 trip begin of a While (no
// iterator).
void probe_mark_forward(KernelCtx& c) {
  auto* r = const_cast<Recorder*>(static_cast<const Recorder*>(c.udata));
  const int32_t node = c.idata[1];
  switch (c.idata[0]) {
    case 0:
      ++r->work;
      break;
    case 1:
      r->loop_begin(node);
      break;
    case 2:
    case 5:
      r->trip_begin(node, c.in[0].data[0], c.idata[0] == 2);
      break;
    case 3:
      r->trip_end(node);
      break;
    default:
      r->loop_end(node);
      break;
  }
  c.out.data[0] = 0.0;
}

// A listing of the plan's node tree, for STANLI_LOOP_DUMP.
void dump_plan(const PlanInfo& I, const Node& n, int depth, std::string& s) {
  static const char* kinds[] = {"Seq",   "Call",  "Alias",    "If",    "For",
                                "While", "Break", "Continue", "Target"};
  s += std::string((size_t)depth * 2, ' ') + "#" + std::to_string(I.id(n)) +
       " " + ((size_t)n.kind < 9 ? kinds[(size_t)n.kind] : "?");
  switch (n.kind) {
    case Node::KernelCall: {
      const GOp& op = I.p.body.ops[(size_t)n.op];
      s += " opcode=" + std::to_string(op.opcode) +
           " v=" + std::to_string(op.variant) + " out=s" +
           std::to_string(op.out) +
           (n.storage == Node::InPlace ? "(inplace)" : "") + " in=";
      for (int j = 0; j < op.n_in; ++j)
        s += "s" + std::to_string(op.in[j]) + ",";
      break;
    }
    case Node::Alias:
      s += " s" + std::to_string(n.dst) + "=s" + std::to_string(n.src);
      break;
    case Node::If:
    case Node::While:
      s += " cond=s" + std::to_string(n.condition);
      break;
    case Node::For:
      s += " s" + std::to_string(n.iterator) + " in s" +
           std::to_string(n.lower) + ":s" + std::to_string(n.upper);
      break;
    case Node::Target:
      s += " s" + std::to_string(n.src);
      break;
    default:
      break;
  }
  s += "\n";
  for (const Node& c : n.children) dump_plan(I, c, depth + 1, s);
}

// A plain listing of a function, for STANLI_LOOP_DUMP.
void dump_region(const Module& m, uint32_t r, int depth, std::string& s) {
  const Region& reg = m.regions[r];
  const std::string pad((size_t)depth * 2, ' ');
  if (!reg.args.empty()) {
    s += pad + "args";
    for (ValueId a : reg.args) s += " %" + std::to_string(a.v);
    s += "\n";
  }
  for (uint32_t oi : reg.ops) {
    const Op& op = m.ops[oi];
    s += pad;
    for (int k = 0; k < op.n_out; ++k)
      s += "%" + std::to_string(m.out(op, k).v) + "[" +
           std::to_string(m.type(m.out(op, k)).size()) + "] ";
    s += "= k" + std::to_string((int)op.kind) + "." + std::to_string(op.sub) +
         " aux=" + std::to_string(op.aux);
    if (op.kind == OpKind::CallKernel)
      s += " opcode=" + std::to_string(m.sites[op.aux].opcode);
    if (op.kind == OpKind::Const) s += " c=" + std::to_string(m.pool[op.aux]);
    for (int k = 0; k < op.n_in; ++k) s += " %" + std::to_string(m.in(op, k).v);
    s += "\n";
    for (int k = 0; k < op.n_regions; ++k) {
      s += pad + " region" + std::to_string(k) + ":\n";
      dump_region(m, op.first_region + (uint32_t)k, depth + 2, s);
    }
  }
}
std::string dump_function(const Module& m, uint32_t fn) {
  const Function& f = m.functions[fn];
  std::string s = "fn " + std::to_string(fn) + " params";
  for (ValueId p : f.params) s += " %" + std::to_string(p.v);
  s += " results";
  for (ValueId p : f.results) s += " %" + std::to_string(p.v);
  s += "\n";
  dump_region(m, f.body, 1, s);
  return s;
}

// The cell that a one-cell dynamic index call selects, from its selectors
// alone: the position helpers read only the extents of the base, of the
// right-hand side and of the output, never their values.
struct CellSpec {
  const DynamicIndexSpec* spec = nullptr;
  bool update = false;
  int n_in = 0;  // of the call
  int rhs = -1;
  int64_t base_len = 0, rhs_len = 0, out_len = 0;
  std::vector<int> selectors;  // the call's input of each kernel input
  uint8_t variant = 0;
};
void index_cell_forward(KernelCtx& c) {
  const auto& cs = *static_cast<const CellSpec*>(c.udata);
  static double no_values[1] = {0.0};
  KernelCtx call;
  call.n_in = cs.n_in;
  call.variant = cs.variant;
  call.udata = cs.spec;
  call.eval_state = c.eval_state;
  call.in[0] = Desc{no_values, cs.base_len};
  if (cs.rhs > 0) call.in[cs.rhs] = Desc{no_values, cs.rhs_len};
  for (size_t k = 0; k < cs.selectors.size(); ++k)
    call.in[cs.selectors[k]] = c.in[k];
  call.out = Desc{no_values, cs.out_len};
  double cell = -1.0;
  const int64_t n = cs.update ? index_update_positions(*cs.spec, call, &cell, 1)
                              : index_read_positions(*cs.spec, call, &cell, 1);
  if (n != 1) throw std::logic_error("StanLIR loop: index selects no cell");
  c.out.data[0] = cell;
}

std::shared_ptr<const void> borrow(const void* p) {
  return std::shared_ptr<const void>(std::shared_ptr<const void>(), p);
}

// ---------------------------------------------------------------------------
// Lowering

enum class Mode { Plain, Probe, Table };
enum : uint8_t { kDead = 0, kReal = 1, kVirtual = 2, kUnknown = 3 };

struct Ent {
  ValueId v;
  uint8_t st = kDead;
};

class Lowerer {
 public:
  Lowerer(PlanInfo& info, const Analysis* analysis, Mode mode, Module& m,
          const LoopLowerOptions& opt, LoopProgram* prog, Recorder* rec,
          const std::vector<uint8_t>* hoisted,
          const std::vector<std::vector<double>>* hoisted_values,
          std::vector<double>* data)
      : I(info),
        p(info.p),
        A(analysis),
        mode_(mode),
        m_(m),
        b(m),
        opt_(opt),
        prog_(prog),
        rec_(rec),
        hoisted_(hoisted),
        hoisted_values_(hoisted_values),
        data_(data) {}

  // The function's index. Plain and Table: results are the outputs, the
  // plain target sum and the compensated state. Probe: no results.
  uint32_t build() {
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    top_ = b.current_region();
    env_.assign((size_t)I.NS, Ent{});
    carried_count_.assign((size_t)I.NS, 0);
    node_site_.assign(I.nodes.size(), -1);
    c_zero_ = b.constant(0.0);
    c_false_ = b.cast(CastOp::ToI1, c_zero_);
    c_true_ = b.cast(CastOp::ToI1, b.constant(1.0));
    c_one_i_ = b.constant_i32(1);
    c_zero_i_ = b.constant_i32(0);
    bind_imports();
    if (mode_ == Mode::Table) {
      cur_ = c_zero_i_;
      TableRef ref{prog_->table.data(), (int64_t)prog_->table.size()};
      auto owned = std::make_shared<TableRef>(ref);
      KernelSite s;
      s.opcode = STANLI_JIT_SITE_TABLE_READ;
      s.forward = table_read_forward;
      s.n_in = 1;
      s.udata = owned;
      s.may_throw = false;
      s.primal_read_mask = 0;
      s.rematerializable = true;
      table_site_ = b.add_site(std::move(s));
      len_c_[1] = c_one_i_;
      for (int64_t len : A->event_len)
        if (!len_c_.count(len)) len_c_[len] = b.constant_i32((int32_t)len);
      hoisted_v_.assign(A->event_len.size(), ValueId{});
      for (size_t e = 0; e < A->event_len.size(); ++e) {
        if (!(*hoisted_)[e]) continue;
        const int64_t at = (int64_t)data_->size();
        const auto& v = (*hoisted_values_)[e];
        data_->insert(data_->end(), v.begin(), v.end());
        hoisted_v_[e] = b.data(slot_type(A->event_len[e]), at);
      }
    }
    if (mode_ == Mode::Plain) {
      plain(p.root);
    } else {
      tnode(p.root);
      events(A->final_events);
    }
    std::vector<ValueId> results;
    if (mode_ != Mode::Probe) {
      for (int s : p.outputs) results.push_back(get(s));
      if (p.has_target) results.push_back(get(I.T));
      if (I.compensated) results.push_back(get(I.C));
    }
    b.set_results(results);
    return fn;
  }

 private:
  struct Flow {
    ValueId brk, cnt;
  };
  struct Yields {
    std::vector<int> slots;
    bool brk = false, cnt = false, cur = false;
  };

  // --- environment

  ValueId get(int s) const {
    const Ent& e = env_[(size_t)s];
    if (e.st != kReal)
      throw std::logic_error("StanLIR loop lowering: slot " +
                             std::to_string(s) + " has no value here");
    return e.v;
  }
  void put(int s, ValueId v) { env_[(size_t)s] = Ent{v, kReal}; }
  void mark(int s, uint8_t st) { env_[(size_t)s] = Ent{ValueId{}, st}; }

  // A value at the top of the function, which dominates every use.
  ValueId top_const(const std::vector<double>& x) {
    const uint32_t here = b.current_region();
    b.set_region(top_);
    const ValueId v = b.constant_vec(x);
    b.set_region(here);
    auto& ops = m_.regions[top_].ops;
    std::rotate(ops.begin(), ops.end() - 1, ops.end());
    return v;
  }
  // A slot's value, or zeros where no path that reaches here wrote it (no
  // path that continues from here reads it before writing it).
  ValueId get_or_zero(int s) {
    const uint8_t st = env_[(size_t)s].st;
    if (st == kReal) return env_[(size_t)s].v;
    if (st != kDead) return get(s);  // throws
    const int64_t len = I.len(s);
    auto it = zeros_.find(len);
    if (it != zeros_.end()) return it->second;
    const ValueId z = top_const(std::vector<double>((size_t)len, 0.0));
    zeros_.emplace(len, z);
    return z;
  }

  std::vector<ValueId> collect(const Yields& y) {
    std::vector<ValueId> v;
    for (int s : y.slots) v.push_back(get_or_zero(s));
    if (y.brk) v.push_back(flow_.brk);
    if (y.cnt) v.push_back(flow_.cnt);
    if (y.cur) v.push_back(cur_);
    return v;
  }
  void assign(const Yields& y, const std::vector<ValueId>& v, size_t at = 0) {
    for (int s : y.slots) put(s, v[at++]);
    if (y.brk) flow_.brk = v[at++];
    if (y.cnt) flow_.cnt = v[at++];
    if (y.cur) cur_ = v[at++];
  }

  // Imports, fills and the zero initial values of the slots live on entry.
  void bind_imports() {
    if (prog_) {
      prog_->imports.assign(p.imports.size(), LoopProgram::ImportBinding{});
      prog_->n_params = 0;
    }
    std::vector<ValueId> import_value(p.imports.size());
    for (size_t k = 0; k < p.imports.size(); ++k) {
      const auto& in = p.imports[k];
      const int64_t len = I.len(in.slot);
      if (mode_ == Mode::Probe) {
        if (!in.data_only) continue;
        const int64_t at = (int64_t)data_->size();
        data_->resize(data_->size() + (size_t)len, 0.0);
        import_value[k] = b.data(slot_type(len), at);
        continue;
      }
      LoopProgram::ImportBinding& bind = prog_->imports[k];
      bind.len = len;
      if (in.active) {
        bind.param = true;
        bind.offset = prog_->n_params;
        prog_->n_params += len;
        import_value[k] = b.param(slot_type(len));
      } else {
        bind.offset = (int64_t)data_->size();
        data_->resize(data_->size() + (size_t)len, 0.0);
        import_value[k] = b.data(slot_type(len), bind.offset);
      }
    }
    std::vector<const std::vector<double>*> fill((size_t)I.nslots, nullptr);
    for (const auto& f : p.fills) fill[(size_t)f.first] = &f.second;
    I.entry_live.each([&](int s) {
      if (s == I.T) {
        if (mode_ == Mode::Probe)
          mark(s, kUnknown);
        else
          put(s, c_zero_);
        return;
      }
      if (s == I.C) {
        if (mode_ == Mode::Probe)
          mark(s, kUnknown);
        else
          put(s, b.constant_vec(std::vector<double>(kCompensatedState, 0.0)));
        return;
      }
      const int imp = I.import_of[(size_t)s];
      if (imp >= 0) {
        if (import_value[(size_t)imp].valid())
          put(s, import_value[(size_t)imp]);
        else
          mark(s, kUnknown);
        return;
      }
      if (fill[(size_t)s]) {
        put(s, b.constant_vec(*fill[(size_t)s]));
        return;
      }
      put(s, b.constant_vec(std::vector<double>((size_t)I.len(s), 0.0)));
    });
  }

  // --- kernel calls

  uint32_t site_for(const Node& n) {
    int64_t& cached = node_site_[(size_t)I.id(n)];
    if (cached >= 0) return (uint32_t)cached;
    const GOp& op = p.body.ops[(size_t)n.op];
    KernelSite s;
    s.opcode = op.opcode;
    s.variant = op.variant;
    s.n_in = (uint8_t)op.n_in;
    s.forward = n.forward;
    s.backward = n.backward;
    s.scratch_len = n.kernel_scratch;
    if (op.idata && op.n_idata > 0)
      s.idata.assign(op.idata, op.idata + op.n_idata);
    s.udata = borrow(op.udata);
    s.dyn_lengths = op.dyn_lengths;
    s.dyn_extent_in = op.dyn_extent_in;
    s.dyn_capacity = op.dyn_capacity;
    const Kernel* reg = find_kernel(op.opcode);
    const bool canonical = reg && n.backward && n.backward == reg->backward &&
                           n.forward == reg->forward && !op.dyn_lengths;
    if (canonical && op.opcode == OP_INDEX_DYNAMIC) {
      // index_backward reads the selectors and only the extent of in[0].
      s.primal_read_mask = (uint8_t)(0x3Fu & ~1u & ((1u << op.n_in) - 1));
    } else if (canonical && op.opcode == OP_SET_INDEX_DYNAMIC && op.udata) {
      // set_index_backward reads the selectors, never the base, the
      // right-hand side or the result.
      const auto& spec = *static_cast<const DynamicIndexSpec*>(op.udata);
      const int rhs = spec.input_count == 0 ? 2 : spec.rhs_input;
      uint8_t mask = 0;
      for (int k = 1; k < rhs && k < op.n_in; ++k) mask |= (uint8_t)(1u << k);
      s.primal_read_mask = rhs > 0 && rhs < op.n_in ? mask : 0xFF;
    } else if (canonical && reg->primal_reads) {
      s.primal_reads = reg->primal_reads;
    }
    const uint32_t site = b.add_site(std::move(s));
    cached = site;
    return site;
  }

  // A scalar call whose StanLIR op computes the same value and adjoints.
  bool native(const Node& n, const GOp& op, const std::vector<ValueId>& ins) {
    if (!opt_.native_scalars || n.storage == Node::InPlace || op.out2 >= 0 ||
        op.dyn_lengths || I.len(op.out) != 1)
      return false;
    for (int k = 0; k < op.n_in; ++k)
      if (I.len(op.in[k]) != 1) return false;
    if (op.opcode == OP_EXPV || op.opcode == OP_LOGV) {
      // On one element the registered kernels compute std::exp and
      // std::log (Eigen's scalar path), and their pullbacks add
      // out_adj * out and out_adj / in, as the Exp and Log rules do.
      const Kernel* k = find_kernel(op.opcode);
      if (!k || n.forward != k->forward || n.backward != k->backward ||
          op.n_in != 1)
        return false;
      put(op.out,
          b.unary(op.opcode == OP_EXPV ? UnaryOp::Exp : UnaryOp::Log, ins[0]));
      if (prog_) ++prog_->native_ops;
      return true;
    }
    if (!builtin_scalar_call(op.opcode, n.forward, n.backward)) return false;
    ValueId y;
    switch (op.opcode) {
      case OP_ADD:
      case OP_SUB:
      case OP_MUL:
        if (op.variant != 0 || op.n_in != 2) return false;
        y = b.binary(op.opcode == OP_ADD   ? BinaryOp::Add
                     : op.opcode == OP_SUB ? BinaryOp::Sub
                                           : BinaryOp::Mul,
                     ins[0], ins[1]);
        break;
      case OP_NEG:
        if (op.variant != 0 || op.n_in != 1) return false;
        y = b.unary(UnaryOp::Neg, ins[0]);
        break;
      case OP_COMPARE: {
        if (op.n_in < 1 || op.n_in > 2) return false;
        const ValueId rhs = op.n_in == 2 ? ins[1] : c_zero_;
        static constexpr CmpOp kCmp[] = {CmpOp::Lt, CmpOp::Le, CmpOp::Gt,
                                         CmpOp::Ge, CmpOp::Eq, CmpOp::Ne};
        if (op.variant < 6)
          y = b.cmp(kCmp[op.variant], ins[0], rhs);
        else if (op.variant == 6)
          y = b.cmp(CmpOp::Eq, ins[0], c_zero_);
        else
          return false;
        // The slot holds 1.0 or 0.0, as compare_forward writes.
        y = b.cast(CastOp::ToF64, y);
        break;
      }
      case OP_SELECT:
        if (op.n_in != 3) return false;
        y = b.select(ins[0], ins[1], ins[2]);
        break;
      default:
        return false;
    }
    put(op.out, y);
    if (prog_) ++prog_->native_ops;
    return true;
  }

  void kernel(const Node& n) {
    const GOp& op = p.body.ops[(size_t)n.op];
    if (opt_.native_scalars && single_cell_index(I, n)) {
      split_kernel(n, false);
      return;
    }
    std::vector<ValueId> ins;
    for (int k = 0; k < op.n_in; ++k) ins.push_back(get(op.in[k]));
    if (native(n, op, ins)) return;
    const uint32_t site = site_for(n);
    const bool in_place = n.storage == Node::InPlace;
    std::vector<ValueId> outs{
        b.new_value(slot_type(I.len(in_place ? op.in[0] : op.out)))};
    if (op.out2 >= 0) outs.push_back(b.new_value(Type::scalar()));
    const uint8_t flags =
        (uint8_t)(kMayThrow | (is_effectful_op(op.opcode) ? kEffect : 0));
    b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins, outs, site,
           0, flags);
    put(in_place ? op.in[0] : op.out, outs[0]);
    if (op.out2 >= 0) put(op.out2, outs[1]);
    if (prog_) ++prog_->kernel_calls;
  }

  void target(const Node& n) {
    const ValueId x = get(n.src);
    put(I.T, b.binary(BinaryOp::Add, get(I.T), x));
    if (I.compensated) {
      if (comp_site_ == kNone) {
        KernelSite s;
        s.forward = compensated_add_forward;
        s.n_in = 2;
        s.may_throw = false;
        s.primal_read_mask = 0;
        comp_site_ = b.add_site(std::move(s));
      }
      const ValueId y = b.new_value(Type::vec((int32_t)kCompensatedState));
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {get(I.C), x},
             {y}, comp_site_, 0, 0);
      put(I.C, y);
    }
  }

  // The checked bounds of a For, as I32 values.
  std::pair<ValueId, ValueId> bounds(const Node& n) {
    if (bounds_site_ == kNone) {
      KernelSite s;
      s.opcode = STANLI_JIT_SITE_LOOP_BOUNDS;
      s.forward = loop_bounds_forward;
      s.n_in = 2;
      s.primal_read_mask = 0;
      bounds_site_ = b.add_site(std::move(s));
    }
    const ValueId lo = b.new_value(Type::scalar(Elem::I32));
    const ValueId hi = b.new_value(Type::scalar(Elem::I32));
    b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward,
           {get(n.lower), get(n.upper)}, {lo, hi}, bounds_site_, 0, kMayThrow);
    return {lo, hi};
  }

  // --- events: reads of recorded values

  // `control`: the condition or bounds of a table If or For. Reading one
  // is not work by itself unless the value can leave a trip as a carried
  // value of an enclosing loop.
  void events(const std::vector<Event>& evs, bool control = false) {
    for (const Event& e : evs) {
      if (e.node >= 0) {
        cell_event(e);
        continue;
      }
      if (mode_ == Mode::Probe) {
        rec_->event_work[(size_t)e.id] =
            !control || carried_count_[(size_t)e.slot] > 0;
        if (rec_sites_.size() <= (size_t)e.id)
          rec_sites_.resize((size_t)e.id + 1, kNone);
        uint32_t& site = rec_sites_[(size_t)e.id];
        if (site == kNone) {
          KernelSite s;
          s.forward = probe_record_forward;
          s.n_in = 1;
          s.idata = {e.id};
          s.udata = borrow(rec_);
          s.primal_read_mask = 0;
          site = b.add_site(std::move(s));
        }
        const ValueId dummy = b.new_value(Type::scalar());
        b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {get(e.slot)},
               {dummy}, site, 0, kEffect);
        continue;
      }
      if ((*hoisted_)[(size_t)e.id]) {
        put(e.slot, hoisted_v_[(size_t)e.id]);
        continue;
      }
      const int64_t len = I.len(e.slot);
      const ValueId y = b.new_value(slot_type(len));
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {cur_}, {y},
             table_site_, 0, 0);
      cur_ = b.binary(BinaryOp::IAdd, cur_, len_c_.at(len));
      put(e.slot, y);
    }
  }

  // Probe: a mark for the Recorder (see probe_mark_forward).
  void probe_mark(int32_t what, int32_t node, ValueId x) {
    KernelSite s;
    s.forward = probe_mark_forward;
    s.n_in = 1;
    s.idata = {what, node};
    s.udata = borrow(rec_);
    s.primal_read_mask = 0;
    const uint32_t site = b.add_site(std::move(s));
    const ValueId dummy = b.new_value(Type::scalar());
    b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {x}, {dummy},
           site, 0, kEffect);
  }
  void probe_work() {
    if (mode_ == Mode::Probe) probe_mark(0, -1, c_zero_);
  }
  // Table: the next table value, a scalar.
  ValueId table_scalar() {
    const ValueId y = b.new_value(Type::scalar());
    b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {cur_}, {y},
           table_site_, 0, 0);
    cur_ = b.binary(BinaryOp::IAdd, cur_, len_c_.at(1));
    return y;
  }

  // The site of a kernel that computes and checks the cell of a one-cell
  // index call from its selectors, which go in `ins`.
  uint32_t cell_site(const Node& n, std::vector<ValueId>& ins) {
    const GOp& op = p.body.ops[(size_t)n.op];
    auto cs = std::make_shared<CellSpec>();
    cs->spec = static_cast<const DynamicIndexSpec*>(op.udata);
    cs->update = op.opcode == OP_SET_INDEX_DYNAMIC;
    cs->n_in = op.n_in;
    cs->variant = op.variant;
    cs->rhs = -1;
    if (cs->update)
      cs->rhs = cs->spec->input_count == 0 ? 2 : cs->spec->rhs_input;
    cs->base_len = I.len(op.in[0]);
    if (cs->rhs > 0) cs->rhs_len = I.len(op.in[cs->rhs]);
    cs->out_len = cs->update ? cs->base_len : 1;
    for (int j = 1; j < op.n_in; ++j) {
      if (j == cs->rhs) continue;
      cs->selectors.push_back(j);
      ins.push_back(get(op.in[j]));
    }
    KernelSite site;
    site.forward = index_cell_forward;
    site.n_in = (uint8_t)ins.size();
    site.udata = cs;
    site.primal_read_mask = 0;
    return b.add_site(std::move(site));
  }

  // The cell of a split index call: computed and recorded by the probe,
  // read from the table by the program.
  void cell_event(const Event& e) {
    const Node& n = *I.nodes[(size_t)e.node];
    const GOp& op = p.body.ops[(size_t)n.op];
    ValueId cell;
    if (mode_ == Mode::Probe) {
      std::vector<ValueId> ins;
      const uint32_t si = cell_site(n, ins);
      cell = b.new_value(Type::scalar());
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins, {cell}, si,
             0, kMayThrow);
      rec_->event_work[(size_t)e.id] = 1;
      if (rec_sites_.size() <= (size_t)e.id)
        rec_sites_.resize((size_t)e.id + 1, kNone);
      uint32_t& rs = rec_sites_[(size_t)e.id];
      if (rs == kNone) {
        KernelSite r;
        r.forward = probe_record_forward;
        r.n_in = 1;
        r.idata = {e.id};
        r.udata = borrow(rec_);
        r.primal_read_mask = 0;
        rs = b.add_site(std::move(r));
      }
      const ValueId dummy = b.new_value(Type::scalar());
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {cell}, {dummy},
             rs, 0, kEffect);
      return;
    }
    if ((*hoisted_)[(size_t)e.id]) {
      cell = hoisted_v_[(size_t)e.id];
    } else {
      cell = b.new_value(Type::scalar());
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {cur_}, {cell},
             table_site_, 0, 0);
      cur_ = b.binary(BinaryOp::IAdd, cur_, len_c_.at(1));
    }
    cells_[(size_t)e.node] = cell;
  }

  // A split index call: Extract reads the cell, Insert writes it. Without
  // a recorded cell, a kernel computes it first; an Insert then updates the
  // container in place where its old value is dead (coalesce_versions).
  void split_kernel(const Node& n, bool recorded = true) {
    const GOp& op = p.body.ops[(size_t)n.op];
    ValueId cell;
    if (recorded) {
      cell = cells_.at((size_t)I.id(n));
    } else {
      std::vector<ValueId> ins;
      const uint32_t site = cell_site(n, ins);
      cell = b.new_value(Type::scalar());
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins, {cell},
             site, 0, kMayThrow);
    }
    if (op.opcode == OP_INDEX_DYNAMIC) {
      put(op.out, b.extract(get(op.in[0]), {cell}));
    } else {
      const auto& spec = *static_cast<const DynamicIndexSpec*>(op.udata);
      const int rhs = spec.input_count == 0 ? 2 : spec.rhs_input;
      const ValueId y = b.insert(get(op.in[0]), {cell}, get(op.in[rhs]));
      put(n.storage == Node::InPlace ? op.in[0] : op.out, y);
    }
    if (prog_) ++prog_->native_ops;
  }

  const Ann& ann(const Node& n) const { return A->ann[(size_t)I.id(n)]; }

  // --- plain lowering: every node as written

  void plain(const Node& n) {
    switch (n.kind) {
      case Node::Sequence:
        plain_seq(n, 0);
        return;
      case Node::KernelCall:
        kernel(n);
        return;
      case Node::Alias:
        if (n.dst != n.src) put(n.dst, get(n.src));
        return;
      case Node::Target:
        target(n);
        return;
      case Node::If:
        plain_if(n);
        return;
      case Node::For:
        if (I.loop_brk[(size_t)I.id(n)])
          plain_for_exits(n);
        else
          plain_for(n);
        return;
      case Node::While:
        plain_while(n);
        return;
      case Node::Break:
        flow_.brk = c_true_;
        return;
      case Node::Continue:
        flow_.cnt = c_true_;
        return;
    }
  }

  // The flags a subtree may set, among those of the current loop.
  void exit_flags(const Node& n, Yields& y) const {
    const int k = I.id(n);
    y.brk = flow_.brk.valid() && I.exits_brk[(size_t)k];
    y.cnt = flow_.cnt.valid() && I.exits_cnt[(size_t)k];
  }

  // Children from..end of a sequence; after a child that may exit, the
  // rest runs under a branch on the flags.
  void plain_seq(const Node& seq, size_t from) {
    const size_t n = seq.children.size();
    for (size_t i = from; i < n; ++i) {
      const Node& child = seq.children[i];
      plain(child);
      const int ck = I.id(child);
      if (i + 1 == n || !(I.exits_brk[(size_t)ck] || I.exits_cnt[(size_t)ck]))
        continue;
      ValueId g;
      if (I.exits_brk[(size_t)ck] && flow_.brk.valid()) g = flow_.brk;
      if (I.exits_cnt[(size_t)ck] && flow_.cnt.valid())
        g = g.valid() ? b.binary(BinaryOp::Or, g, flow_.cnt) : flow_.cnt;
      if (!g.valid()) throw std::logic_error("StanLIR loop: exit flag lost");
      Yields y;
      SlotSet w(I.NS);
      for (size_t j = i + 1; j < n; ++j) w.unite(I.escapes(seq.children[j]));
      bool rest_brk = false, rest_cnt = false;
      for (size_t j = i + 1; j < n; ++j) {
        const int k = I.id(seq.children[j]);
        rest_brk |= I.exits_brk[(size_t)k] != 0;
        rest_cnt |= I.exits_cnt[(size_t)k] != 0;
      }
      w.each([&](int s) { y.slots.push_back(s); });
      y.brk = flow_.brk.valid() && rest_brk;
      y.cnt = flow_.cnt.valid() && rest_cnt;
      const std::vector<Ent> saved = env_;
      const Flow saved_flow = flow_;
      const std::vector<ValueId> outs = b.if_else(
          g, [&] { return collect(y); },
          [&] {
            plain_seq(seq, i + 1);
            const std::vector<ValueId> r = collect(y);
            env_ = saved;
            flow_ = saved_flow;
            return r;
          });
      assign(y, outs);
      return;
    }
  }

  void plain_if(const Node& n) {
    Yields y;
    I.escapes(n).each([&](int s) { y.slots.push_back(s); });
    exit_flags(n, y);
    const ValueId c = get(n.condition);
    const std::vector<Ent> saved = env_;
    const Flow saved_flow = flow_;
    auto arm = [&](const Node& child) {
      plain(child);
      const std::vector<ValueId> r = collect(y);
      env_ = saved;
      flow_ = saved_flow;
      return r;
    };
    const std::vector<ValueId> outs = b.if_else(
        c, [&] { return arm(n.children[0]); },
        [&] { return arm(n.children[1]); });
    assign(y, outs);
  }

  // Carried slots of a loop: written in it and live at its head (a While:
  // or after its condition block, since the values that the condition
  // block forwards are the loop's results and the body's inputs).
  Yields carried(const Node& n) const {
    const int k = I.id(n);
    Yields y;
    SlotSet live = I.head[(size_t)k];
    if (n.kind == Node::While) live.unite(I.cond_after[(size_t)k]);
    live.intersect(I.writes[(size_t)k]);
    live.each([&](int s) { y.slots.push_back(s); });
    return y;
  }

  // The iterator slot holds doubles, like every slot.
  void put_iterator(const Node& n, ValueId i) {
    put(n.iterator, b.cast(CastOp::ToF64, i));
  }

  void plain_for(const Node& n) {
    const int k = I.id(n);
    const auto lohi = bounds(n);
    const Yields y = carried(n);
    const Flow saved_flow = flow_;
    const std::vector<ValueId> outs = b.for_loop(
        lohi.first, lohi.second, collect(y),
        [&](ValueId i, const std::vector<ValueId>& cv) {
          assign(y, cv);
          put_iterator(n, i);
          flow_ = Flow{ValueId{}, I.loop_cnt[(size_t)k] ? c_false_ : ValueId{}};
          plain(n.children[0]);
          const std::vector<ValueId> r = collect(y);
          return r;
        });
    flow_ = saved_flow;
    assign(y, outs);
  }

  // A For with a Break: a While over the trip index, which stops as soon as
  // the flag is set.
  void plain_for_exits(const Node& n) {
    const int k = I.id(n);
    const auto lohi = bounds(n);
    const ValueId trip = b.binary(BinaryOp::TripCount, lohi.first, lohi.second);
    const Yields y = carried(n);
    const Flow saved_flow = flow_;
    flow_ = Flow{c_false_, ValueId{}};
    std::vector<ValueId> init{c_zero_i_, c_false_};
    for (ValueId v : collect(y)) init.push_back(v);
    const std::vector<ValueId> outs = b.while_loop(
        init,
        [&](const std::vector<ValueId>& cv) {
          const ValueId more = b.cmp(CmpOp::Lt, cv[0], trip);
          const ValueId go =
              b.binary(BinaryOp::And, more, b.unary(UnaryOp::Not, cv[1]));
          return std::make_pair(go, cv);
        },
        [&](const std::vector<ValueId>& fv) {
          assign(y, fv, 2);
          put_iterator(n, b.binary(BinaryOp::IAdd, lohi.first, fv[0]));
          flow_ = Flow{fv[1], I.loop_cnt[(size_t)k] ? c_false_ : ValueId{}};
          plain(n.children[0]);
          std::vector<ValueId> r{b.binary(BinaryOp::IAdd, fv[0], c_one_i_),
                                 flow_.brk};
          for (ValueId v : collect(y)) r.push_back(v);
          return r;
        });
    flow_ = saved_flow;
    assign(y, outs, 2);
  }

  void plain_while(const Node& n) {
    const Node& cond_block = n.children[0];
    const Node& body = n.children[1];
    const bool body_brk = I.exits_brk[(size_t)I.id(body)] != 0;
    const bool body_cnt = I.exits_cnt[(size_t)I.id(body)] != 0;
    const bool cond_brk = I.exits_brk[(size_t)I.id(cond_block)] != 0;
    const bool cond_cnt = I.exits_cnt[(size_t)I.id(cond_block)] != 0;
    const Yields y = carried(n);
    const Flow saved_flow = flow_;
    std::vector<ValueId> init = collect(y);
    if (body_brk) init.push_back(c_false_);
    // The condition block, then the condition and the slots.
    auto run_cond = [&]() {
      flow_ = Flow{cond_brk ? c_false_ : ValueId{},
                   cond_cnt ? c_false_ : ValueId{}};
      plain(cond_block);
      ValueId go = b.cmp(CmpOp::Ne, get(n.condition), c_zero_);
      if (cond_brk)
        go = b.binary(BinaryOp::And, go, b.unary(UnaryOp::Not, flow_.brk));
      std::vector<ValueId> r{go};
      for (ValueId v : collect(y)) r.push_back(v);
      if (body_brk) r.push_back(c_false_);
      return r;
    };
    const std::vector<ValueId> outs = b.while_loop(
        init,
        [&](const std::vector<ValueId>& cv) {
          assign(y, cv);
          if (!body_brk) {
            std::vector<ValueId> r = run_cond();
            const ValueId go = r[0];
            r.erase(r.begin());
            return std::make_pair(go, r);
          }
          const std::vector<Ent> saved = env_;
          const ValueId stopped = cv.back();
          std::vector<ValueId> r = b.if_else(
              stopped,
              [&] {
                std::vector<ValueId> v{c_false_};
                v.insert(v.end(), cv.begin(), cv.end());
                return v;
              },
              [&] {
                std::vector<ValueId> v = run_cond();
                env_ = saved;
                return v;
              });
          const ValueId go = r[0];
          r.erase(r.begin());
          return std::make_pair(go, r);
        },
        [&](const std::vector<ValueId>& fv) {
          assign(y, fv);
          flow_ = Flow{body_brk ? fv.back() : ValueId{},
                       body_cnt ? c_false_ : ValueId{}};
          plain(body);
          std::vector<ValueId> r = collect(y);
          if (body_brk) r.push_back(flow_.brk);
          return r;
        });
    flow_ = saved_flow;
    assign(y, outs);
  }

  // --- table lowering (Probe and Table modes)

  void skip(const Node& n) {
    I.writes[(size_t)I.id(n)].each([&](int s) { mark(s, kVirtual); });
  }
  void unknown(const Node& n) {
    I.writes[(size_t)I.id(n)].each([&](int s) { mark(s, kUnknown); });
  }

  void tnode(const Node& n) {
    const Ann& a = ann(n);
    if (mode_ == Mode::Table && !a.runtime) {
      skip(n);
      return;
    }
    events(a.pre, a.table && (n.kind == Node::If || n.kind == Node::For));
    switch (n.kind) {
      case Node::Sequence:
        for (const Node& c : n.children) tnode(c);
        return;
      case Node::KernelCall: {
        if (mode_ == Mode::Probe) {
          if (a.data_only) {
            kernel(n);
          } else {
            unknown(n);
            probe_work();
          }
          return;
        }
        if (a.data_only)
          throw std::logic_error("StanLIR loop: data-only call at run time");
        if (a.split)
          split_kernel(n);
        else
          kernel(n);
        return;
      }
      case Node::Alias: {
        if (n.dst == n.src) return;
        if (mode_ == Mode::Probe) {
          env_[(size_t)n.dst] = env_[(size_t)n.src];
          if (!a.alias_virtual) probe_work();
          return;
        }
        if (a.alias_virtual)
          mark(n.dst, kVirtual);
        else
          put(n.dst, get(n.src));
        return;
      }
      case Node::Target:
        if (mode_ == Mode::Probe) {
          mark(I.T, kUnknown);
          if (I.compensated) mark(I.C, kUnknown);
          probe_work();
        } else {
          target(n);
        }
        return;
      case Node::If:
        if (!a.table) {
          if (mode_ == Mode::Probe) {
            unknown(n);
            probe_work();
          } else {
            plain(n);
          }
          return;
        }
        table_if(n, a);
        return;
      case Node::For:
        if (!a.table) {
          if (mode_ == Mode::Probe) {
            unknown(n);
            probe_work();
          } else {
            plain(n);
          }
          return;
        }
        table_for(n, a);
        return;
      case Node::While:
        if (!a.table) {
          if (mode_ == Mode::Probe) {
            unknown(n);
            probe_work();
          } else {
            plain(n);
          }
          return;
        }
        table_while(n, a);
        return;
      case Node::Break:
      case Node::Continue:
        throw std::logic_error("StanLIR loop: exit outside an opaque loop");
    }
  }

  void table_if(const Node& n, const Ann& a) {
    const int k = I.id(n);
    SlotSet w = I.writes[(size_t)I.id(n.children[0])];
    w.unite(I.writes[(size_t)I.id(n.children[1])]);
    const SlotSet& live = I.after[(size_t)k];
    Yields y;
    w.each([&](int s) {
      if (!live.has(s)) return;
      if (mode_ == Mode::Probe ? a.join_D.has(s) : !a.join_V.has(s))
        y.slots.push_back(s);
    });
    y.cur = mode_ == Mode::Table && a.inner_events;
    const ValueId c = get(n.condition);
    const std::vector<Ent> saved = env_;
    const ValueId saved_cur = cur_;
    auto arm = [&](int which) {
      tnode(n.children[(size_t)which]);
      events(a.arm_end[which]);
      const std::vector<ValueId> r = collect(y);
      env_ = saved;
      cur_ = saved_cur;
      return r;
    };
    const std::vector<ValueId> outs =
        b.if_else(c, [&] { return arm(0); }, [&] { return arm(1); });
    w.each([&](int s) {
      if (mode_ == Mode::Probe)
        mark(s, kUnknown);
      else
        mark(s, live.has(s) ? kVirtual : kDead);
    });
    assign(y, outs);
  }

  void table_for(const Node& n, const Ann& a) {
    const int k = I.id(n);
    const auto lohi = bounds(n);
    events(a.loop_entry);
    const SlotSet& w = I.writes[(size_t)k];
    const SlotSet& hl = I.head[(size_t)k];
    Yields y;
    w.each([&](int s) {
      if (!hl.has(s)) return;
      if (mode_ == Mode::Probe ? a.head_D.has(s) : !a.head_V.has(s))
        y.slots.push_back(s);
    });
    y.cur = mode_ == Mode::Table && a.inner_events;
    auto other = [&]() {
      w.each([&](int s) {
        if (std::find(y.slots.begin(), y.slots.end(), s) != y.slots.end())
          return;
        if (mode_ == Mode::Probe)
          mark(s, kUnknown);
        else
          mark(s, hl.has(s) ? kVirtual : kDead);
      });
    };
    // The probe follows the trips of a loop with run-time work; a
    // compacted loop runs its busy trips, whose count and iterators the
    // table holds.
    const bool trips = mode_ == Mode::Probe && a.runtime;
    const bool compact =
        mode_ == Mode::Table && !A->compact.empty() && A->compact[(size_t)k];
    ValueId lo = lohi.first, hi = lohi.second;
    SlotSet carried_here = w;
    carried_here.intersect(hl);
    if (trips) {
      probe_mark(1, k, c_zero_);
      carried_here.each([&](int s) { ++carried_count_[(size_t)s]; });
    }
    if (compact) {
      lo = c_one_i_;
      hi = b.cast(CastOp::ToI32, table_scalar());
    }
    const std::vector<ValueId> outs = b.for_loop(
        lo, hi, collect(y), [&](ValueId i, const std::vector<ValueId>& cv) {
          assign(y, cv);
          other();
          if (compact)
            put(n.iterator, table_scalar());
          else
            put_iterator(n, i);
          if (trips) probe_mark(2, k, get(n.iterator));
          tnode(n.children[0]);
          events(a.loop_end);
          if (trips) probe_mark(3, k, c_zero_);
          return collect(y);
        });
    if (trips) {
      probe_mark(4, k, c_zero_);
      carried_here.each([&](int s) { --carried_count_[(size_t)s]; });
    }
    other();
    assign(y, outs);
  }

  // A data-only While (see TableAnalyzer::visit_while). The probe runs it
  // as written and records its busy trips; the program runs a For over
  // them.
  void table_while(const Node& n, const Ann& a) {
    const int k = I.id(n);
    const Node& cond_block = n.children[0];
    const Node& body = n.children[1];
    events(a.loop_entry);
    const SlotSet& w = I.writes[(size_t)k];
    const SlotSet& hl = I.head[(size_t)k];
    Yields y;
    if (mode_ == Mode::Probe) {
      // Every data-only slot that the loop forwards, as plain_while does.
      // One that is not live at the head (the condition block writes it
      // first) may have no value after the body.
      SlotSet live = hl;
      live.unite(I.cond_after[(size_t)k]);
      w.each([&](int s) {
        if (live.has(s) && a.join_D.has(s) && (a.head_D.has(s) || !hl.has(s)))
          y.slots.push_back(s);
      });
    } else {
      w.each([&](int s) {
        if (hl.has(s) && !a.head_V.has(s)) y.slots.push_back(s);
      });
    }
    y.cur = mode_ == Mode::Table && a.inner_events;
    auto other = [&]() {
      w.each([&](int s) {
        if (std::find(y.slots.begin(), y.slots.end(), s) != y.slots.end())
          return;
        if (mode_ == Mode::Probe)
          mark(s, kUnknown);
        else
          mark(s, hl.has(s) ? kVirtual : kDead);
      });
    };
    if (mode_ == Mode::Probe) {
      const bool trips = a.runtime;
      SlotSet carried_here = w;
      carried_here.intersect(hl);
      if (trips) {
        probe_mark(1, k, c_zero_);
        carried_here.each([&](int s) { ++carried_count_[(size_t)s]; });
      }
      for (int s : y.slots)
        if (!hl.has(s) && env_[(size_t)s].st != kReal) mark(s, kDead);
      const std::vector<ValueId> outs = b.while_loop(
          collect(y),
          [&](const std::vector<ValueId>& cv) {
            assign(y, cv);
            other();
            tnode(cond_block);
            const ValueId go = b.cmp(CmpOp::Ne, get(n.condition), c_zero_);
            return std::make_pair(go, collect(y));
          },
          [&](const std::vector<ValueId>& fv) {
            assign(y, fv);
            other();
            if (trips) probe_mark(5, k, c_zero_);
            tnode(body);
            events(a.loop_end);
            if (trips) probe_mark(3, k, c_zero_);
            for (int s : y.slots)
              if (!hl.has(s) && env_[(size_t)s].st != kReal) mark(s, kDead);
            return collect(y);
          });
      if (trips) {
        probe_mark(4, k, c_zero_);
        carried_here.each([&](int s) { --carried_count_[(size_t)s]; });
      }
      other();
      assign(y, outs);
      return;
    }
    const ValueId hi = b.cast(CastOp::ToI32, table_scalar());
    const std::vector<ValueId> outs = b.for_loop(
        c_one_i_, hi, collect(y), [&](ValueId, const std::vector<ValueId>& cv) {
          assign(y, cv);
          other();
          tnode(cond_block);
          tnode(body);
          events(a.loop_end);
          return collect(y);
        });
    other();
    assign(y, outs);
    tnode(cond_block);
  }

  PlanInfo& I;
  const StructuredLoop& p;
  const Analysis* A;
  Mode mode_;
  Module& m_;
  Builder b;
  const LoopLowerOptions& opt_;
  LoopProgram* prog_;
  Recorder* rec_;
  const std::vector<uint8_t>* hoisted_;
  const std::vector<std::vector<double>>* hoisted_values_;
  std::vector<double>* data_;

  uint32_t top_ = kNone;
  std::vector<Ent> env_;
  // Probe: per slot, the enclosing loops with trips that carry it.
  std::vector<int> carried_count_;
  Flow flow_;
  ValueId cur_;
  ValueId c_zero_, c_false_, c_true_, c_one_i_, c_zero_i_;
  std::vector<int64_t> node_site_;
  std::unordered_map<int64_t, ValueId> len_c_, zeros_;
  std::unordered_map<size_t, ValueId> cells_;  // per split node
  std::vector<ValueId> hoisted_v_;
  std::vector<uint32_t> rec_sites_;
  uint32_t table_site_ = kNone, comp_site_ = kNone, bounds_site_ = kNone;
};

// Runs the probe of the data-only slice; false if it threw.
bool run_probe(PlanInfo& info, const Analysis& an, bool values_only,
               const std::vector<const double*>& imports,
               const LoopLowerOptions& opt, Recorder& rec) {
  Module m;
  std::vector<double> data;
  Lowerer lower(info, &an, Mode::Probe, m, opt, nullptr, &rec, nullptr, nullptr,
                &data);
  const uint32_t fn = lower.build();
  if (!strict_math()) contract_fma(m);
  coalesce_versions(m, fn);
  layout_values(m);
  // Copy the data-only imports where bind_imports placed them, in order.
  int64_t at = 0;
  for (size_t k = 0; k < info.p.imports.size(); ++k) {
    const auto& in = info.p.imports[k];
    if (!in.data_only) continue;
    const int64_t len = info.len(in.slot);
    std::memcpy(data.data() + at, imports[k], (size_t)len * sizeof(double));
    at += len;
  }
  data.push_back(0.0);  // never empty: the frame always has data bound
  std::vector<double> vals((size_t)m.n_vals, 0.0);
  std::vector<KernelCtx> ctxs(m.sites.size());
  std::vector<const void*> site_fns;
  for (const KernelSite& s : m.sites) {
    site_fns.push_back(reinterpret_cast<const void*>(s.forward));
    site_fns.push_back(reinterpret_cast<const void*>(s.backward));
  }
  EvalState eval;
  eval.values_only = values_only;
  eval.no_reverse = values_only;
  IrFrame frame;
  frame.vals = vals.data();
  frame.n_vals = (int64_t)vals.size();
  frame.data = data.data();
  frame.pool = m.pool.data();
  frame.ctxs = ctxs.data();
  frame.n_ctxs = (int64_t)ctxs.size();
  frame.fns = stanli_jit_default_fns();
  frame.site_fns = site_fns.data();
  frame.eval_state = &eval;
  frame.module = &m;
  frame.mode = values_only ? 1 : 0;
  return interpret(m, fn, frame) == 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// Building a program

std::unique_ptr<LoopProgram> build_loop_program(
    const StructuredLoop& plan, const std::vector<const double*>& imports,
    LoopProgramKind kind, const LoopLowerOptions& options) {
  const bool values_only = kind == LoopProgramKind::Values;
  if (imports.size() != plan.imports.size())
    throw std::logic_error("StanLIR loop: one value per import");
  PlanInfo info(plan);
  if (options.dump) {
    std::string d = "plan:\n";
    dump_plan(info, plan.root, 1, d);
    emit_diagnostic(d);
  }
  auto prog = std::make_unique<LoopProgram>();
  prog->kind = kind;
  prog->has_target = plan.has_target;
  prog->compensated = info.compensated;
  for (int s : plan.outputs) prog->output_len += info.len(s);

  Analysis an;
  std::vector<uint8_t> hoisted;
  std::vector<std::vector<double>> hoisted_values;
  bool tables = false;
  if (!options.data_tables) {
    prog->tables.fallback = "disabled";
  } else {
    TableAnalyzer(info, an).run();
    if (an.data_only_calls == 0) {
      prog->tables.fallback = "no_data_only_work";
    } else {
      Recorder rec;
      rec.events.resize(an.event_len.size());
      rec.event_work.assign(an.event_len.size(), 1);
      rec.loops.resize(info.nodes.size());
      rec.cap = std::max<int64_t>(
          0, options.table_cap_bytes / (int64_t)sizeof(double));
      if (!run_probe(info, an, values_only, imports, options, rec)) {
        prog->tables.fallback = "probe_failed";
      } else {
        hoisted.assign(an.event_len.size(), 0);
        hoisted_values.assign(an.event_len.size(), {});
        int64_t hoisted_doubles = 0;
        for (size_t e = 0; e < an.event_len.size(); ++e) {
          const Recorder::Ev& ev = rec.events[e];
          if (ev.visits == 0) {
            // Data-only control never reaches it, in any evaluation.
            hoisted[e] = 1;
            hoisted_values[e].assign((size_t)an.event_len[e], 0.0);
          } else if (ev.constant) {
            hoisted[e] = 1;
            hoisted_values[e] = ev.first;
          }
          if (hoisted[e]) hoisted_doubles += an.event_len[e];
        }
        int64_t visits = 0;
        for (size_t e = 0; e < an.event_len.size(); ++e)
          visits += rec.events[e].visits;
        // Compact a loop when at least a quarter of its trips are idle: a
        // busy trip then costs one more table read, an idle one nothing.
        an.compact.assign(info.nodes.size(), 0);
        int64_t compacted = 0, skipped = 0;
        for (size_t k = 0; k < info.nodes.size(); ++k) {
          const Recorder::Loop& l = rec.loops[k];
          const int64_t idle = l.trips - l.busy;
          // A table While always runs as a compacted For.
          const bool table_while = info.nodes[k]->kind == Node::While &&
                                   an.ann[k].table && an.ann[k].runtime;
          if (table_while || (idle > 0 && 4 * idle >= l.trips)) {
            an.compact[k] = 1;
            ++compacted;
            skipped += idle;
          }
        }
        if (compacted) TableAnalyzer(info, an).mark_inner();
        prog->tables.hoisted_doubles = hoisted_doubles;
        prog->tables.visits = visits;
        prog->tables.compacted_loops = compacted;
        prog->tables.skipped_trips = skipped;
        if (hoisted_doubles > rec.cap) {
          prog->tables.fallback = "table_cap";
        } else {
          // The table keeps the busy visits of events that vary; the second
          // run stops at the cap.
          rec.cap -= hoisted_doubles;
          rec.keep.assign(an.event_len.size(), 0);
          for (size_t e = 0; e < an.event_len.size(); ++e)
            rec.keep[e] = hoisted[e] ? 0 : 1;
          rec.compact = an.compact;
          const bool ran =
              run_probe(info, an, values_only, imports, options, rec);
          // A second run that differs from the first (a kernel that is not
          // deterministic) leaves the loop without tables.
          bool same = ran;
          for (size_t e = 0; same && e < rec.events.size(); ++e)
            same = rec.events[e].visits2 == rec.events[e].visits;
          for (size_t k = 0; same && k < rec.loops.size(); ++k)
            same = rec.loops[k].trips2 == rec.loops[k].trips &&
                   rec.loops[k].busy2 == rec.loops[k].busy;
          prog->tables.table_doubles = rec.table.size();
          if (ran && rec.overflow) {
            prog->tables.fallback = "table_cap";
          } else if (!same) {
            prog->tables.fallback = "probe_failed";
          } else {
            prog->table = rec.table.take();
            tables = true;
          }
        }
        if (tables) {
          prog->tables.mode = LoopTableMode::Tables;
          prog->tables.fallback = nullptr;
          prog->tables.data_only_calls = an.data_only_calls;
          prog->tables.read_sites = (int64_t)an.event_len.size();
          for (uint8_t h : hoisted) prog->tables.hoisted_sites += h;
        }
      }
    }
  }

  prog->data.clear();
  Lowerer lower(info, tables ? &an : nullptr,
                tables ? Mode::Table : Mode::Plain, prog->m, options,
                prog.get(), nullptr, tables ? &hoisted : nullptr,
                tables ? &hoisted_values : nullptr, &prog->data);
  prog->primal_fn = lower.build();
  if (options.dump)
    emit_diagnostic("lowered:\n" + dump_function(prog->m, prog->primal_fn));
  if (kind != LoopProgramKind::Gradient) {
    run_cleanup_passes(prog->m, prog->primal_fn);
    if (!strict_math()) contract_fma(prog->m);
    coalesce_versions(prog->m, prog->primal_fn);
    layout_values(prog->m);
    if (options.dump)
      emit_diagnostic("primal after cleanup:\n" +
                      dump_function(prog->m, prog->primal_fn));
    return prog;
  }
  prog->ad = build_reverse_ad(prog->m, prog->primal_fn);
  if (options.dump)
    emit_diagnostic("primal after AD:\n" +
                    dump_function(prog->m, prog->primal_fn) + "fwd:\n" +
                    dump_function(prog->m, prog->ad.fwd_fn) + "bwd:\n" +
                    dump_function(prog->m, prog->ad.bwd_fn));
  return prog;
}

// ---------------------------------------------------------------------------
// The engine

uint32_t JitLoopRunner::compile_after_runs(
    const LoopProgram& prog) const noexcept {
  // The reverse sweep mirrors the forward's loops (its trip counts come off
  // the tape), so the forward functions measure the work.
  const uint32_t fns[] = {prog.ad.fwd_fn, prog.primal_fn};
  return jit_compile_after(estimate_work(prog.m, fns, 2), policy_);
}

std::shared_ptr<const JitRunner> JitLoopRunner::compile(
    const LoopProgram& prog) {
  JitEntries e;
  const char* kind = "values";
  if (prog.kind == LoopProgramKind::Gradient) {
    // The tape-free primal serves no-reverse forwards; the crate ignores a
    // function's role, so it takes the write_array slot.
    e.fwd = prog.ad.fwd_fn;
    e.bwd = prog.ad.bwd_fn;
    e.write_array = prog.primal_fn;
    kind = "gradient";
  } else {
    e.fwd = prog.primal_fn;
    if (prog.kind == LoopProgramKind::NoReverse) kind = "no_reverse";
  }
  return JitRunner::compile(prog.m, e, policy_,
                            std::string("structured_loop ") + kind);
}

// A program's compiled code, made once by the runner at the program's
// compile_after_runs()-th forward and shared by every executor copy that
// runs the program, possibly on other threads.
struct LoopEngine::JitSlot {
  std::mutex mu;
  std::atomic<int64_t> runs{0};
  std::atomic<bool> done{false};
  std::atomic<uint32_t> after{0};        // the runner's count, once known
  std::shared_ptr<const JitRunner> jit;  // set under mu before done

  const JitRunner* current() const {
    return done.load(std::memory_order_acquire) ? jit.get() : nullptr;
  }
  // Counts a forward and compiles at the runner's count. A thread that
  // finds another one compiling keeps interpreting.
  const JitRunner* on_forward(LoopRunner& runner, const LoopProgram& prog) {
    if (done.load(std::memory_order_acquire)) return jit.get();
    uint32_t at = after.load(std::memory_order_relaxed);
    if (at == 0) {
      at = std::max<uint32_t>(1, runner.compile_after_runs(prog));
      after.store(at, std::memory_order_relaxed);
    }
    if (runs.fetch_add(1, std::memory_order_relaxed) + 1 < (int64_t)at)
      return nullptr;
    std::unique_lock<std::mutex> lock(mu, std::try_to_lock);
    if (!lock.owns_lock()) return nullptr;
    if (!done.load(std::memory_order_relaxed)) {
      try {
        jit = runner.compile(prog);
      } catch (...) {
        jit = nullptr;  // out of memory: keep interpreting
      }
      done.store(true, std::memory_order_release);
    }
    return jit.get();
  }
};

// A program and a frame to run it in. Programs, and their compiled code,
// are immutable once built, so executor copies of one plan share them.
struct LoopEngine::Bound {
  std::shared_ptr<const LoopProgram> prog;
  std::shared_ptr<JitSlot> jit;
  std::vector<double> vals, adj, data;
  std::vector<KernelCtx> ctxs;
  std::vector<const void*> site_fns;
  std::vector<ValueId> params;  // per import: its parameter value, if any
  EvalState own_eval;
  IrFrame frame;
  bool seed_params = true;  // active imports do not overlap

  Bound(std::shared_ptr<const LoopProgram> program,
        std::shared_ptr<JitSlot> slot, const StructuredLoop& p)
      : prog(std::move(program)),
        jit(slot ? std::move(slot) : std::make_shared<JitSlot>()) {
    // Overlapping active imports share outer adjoint cells; their totals
    // are then added rather than seeded.
    for (size_t a = 0; a < p.imports.size(); ++a)
      for (size_t c = a + 1; c < p.imports.size(); ++c) {
        const auto& x = p.imports[a];
        const auto& y = p.imports[c];
        if (!x.active || !y.active || x.input != y.input) continue;
        const int64_t xl = p.body.slots[(size_t)x.slot].len;
        const int64_t yl = p.body.slots[(size_t)y.slot].len;
        if (x.offset < y.offset + yl && y.offset < x.offset + xl)
          seed_params = false;
      }
    const Module& m = prog->m;
    vals.assign((size_t)m.n_vals, 0.0);
    if (prog->ad.bwd_fn != kNone)
      adj.assign((size_t)m.functions[prog->ad.bwd_fn].n_adj, 0.0);
    data = prog->data;
    data.push_back(0.0);  // never empty: the frame always has data bound
    ctxs.resize(m.sites.size());
    for (const KernelSite& s : m.sites) {
      site_fns.push_back(reinterpret_cast<const void*>(s.forward));
      site_fns.push_back(reinterpret_cast<const void*>(s.backward));
    }
    const Function& fn = m.functions[prog->primal_fn];
    params.assign(prog->imports.size(), ValueId{});
    size_t next = 0;
    for (size_t k = 0; k < prog->imports.size(); ++k)
      if (prog->imports[k].param) params[k] = fn.params[next++];
    frame.vals = vals.data();
    frame.n_vals = (int64_t)vals.size();
    frame.adj = adj.data();
    frame.n_adj = (int64_t)adj.size();
    frame.data = data.data();
    frame.pool = m.pool.data();
    frame.ctxs = ctxs.data();
    frame.n_ctxs = (int64_t)ctxs.size();
    frame.fns = stanli_jit_default_fns();
    frame.site_fns = site_fns.data();
    frame.eval_state = &own_eval;
    // The loop lowering binds no stateful kernel (frame.states stays null);
    // the message callouts read the module.
    frame.module = &m;
    JitRunner::bind_sites(m, frame);
  }

  // `code` is the program's compiled code, or null for the runner.
  int32_t run(LoopRunner& runner, const JitRunner* code, uint32_t fn) {
    return code ? code->run(prog->m, fn, frame)
                : runner.run(prog->m, fn, frame);
  }
};

LoopEngine::LoopEngine(const StructuredLoop& plan, LoopLowerOptions options,
                       std::unique_ptr<LoopRunner> runner)
    : plan_(plan), options_(options), runner_(std::move(runner)) {
  if (!runner_) {
    JitPolicy policy = options_.jit;
    policy.apply_env();
    runner_ = std::make_unique<JitLoopRunner>(policy);
  }
  if (debug_env("STANLI_NO_LOOP_TABLES")) options_.data_tables = false;
  if (debug_env("STANLI_NO_LOOP_NATIVE_SCALARS"))
    options_.native_scalars = false;
  if (debug_env("STANLI_STRUCTURED_LOOP_DIAGNOSTICS"))
    options_.diagnostics = true;
  if (debug_env("STANLI_LOOP_DUMP")) options_.dump = true;
}

LoopEngine::~LoopEngine() = default;

bool LoopEngine::clone_from(const KernelState& other) {
  const auto* src = dynamic_cast<const LoopEngine*>(&other);
  // Kernel sites borrow the plan's op data, so only a copy of the same plan
  // may share programs.
  if (!src || &src->plan_ != &plan_) return false;
  // Compiled code follows the program when both engines use the same kind
  // of runner.
  const bool same_runner =
      std::strcmp(src->runner_->name(), runner_->name()) == 0;
  for (int k = 0; k < 3; ++k)
    if (src->bound_[k])
      bound_[k] = std::make_unique<Bound>(
          src->bound_[k]->prog, same_runner ? src->bound_[k]->jit : nullptr,
          plan_);
  data_only_ = src->data_only_;
  return true;
}

const LoopProgram* LoopEngine::program(LoopProgramKind kind) const {
  const auto& b = bound_[(size_t)kind];
  return b ? b->prog.get() : nullptr;
}

const JitRunner* LoopEngine::jit(LoopProgramKind kind) const {
  const auto& b = bound_[(size_t)kind];
  return b ? b->jit->current() : nullptr;
}

LoopEngine::Bound& LoopEngine::bind(KernelCtx& ctx, LoopProgramKind kind) {
  const StructuredLoop& p = plan_;
  for (const auto& in : p.imports) {
    const int64_t len = p.body.slots[(size_t)in.slot].len;
    if (in.input >= ctx.n_in || in.offset > ctx.in[in.input].len ||
        len > ctx.in[in.input].len - in.offset)
      throw std::logic_error("structured import exceeds graph input");
  }
  // Programs hold tables computed from the data-only imports, so a change
  // in them drops the programs.
  bool same = true;
  int64_t at = 0;
  for (const auto& in : p.imports) {
    if (!in.data_only) continue;
    const int64_t len = p.body.slots[(size_t)in.slot].len;
    const double* now = ctx.in[in.input].data + in.offset;
    if (same && (at + len > (int64_t)data_only_.size() ||
                 std::memcmp(data_only_.data() + at, now,
                             (size_t)len * sizeof(double))))
      same = false;
    at += len;
  }
  if (!same || at != (int64_t)data_only_.size()) {
    for (auto& b : bound_) b.reset();
    data_only_.clear();
    for (const auto& in : p.imports) {
      if (!in.data_only) continue;
      const int64_t len = p.body.slots[(size_t)in.slot].len;
      const double* now = ctx.in[in.input].data + in.offset;
      data_only_.insert(data_only_.end(), now, now + len);
    }
  }
  // A gradient program also runs no-reverse forwards.
  if (kind == LoopProgramKind::NoReverse &&
      bound_[(size_t)LoopProgramKind::Gradient])
    kind = LoopProgramKind::Gradient;
  std::unique_ptr<Bound>& slot = bound_[(size_t)kind];
  if (!slot) {
    std::vector<const double*> values;
    for (const auto& in : p.imports)
      values.push_back(ctx.in[in.input].data + in.offset);
    std::shared_ptr<const LoopProgram> prog =
        build_loop_program(p, values, kind, options_);
    ++built_;
    if (options_.diagnostics) {
      const LoopTableStats& t = prog->tables;
      emit_diagnostic(
          std::string("stanli_structured stanlir: mode=") +
          (kind == LoopProgramKind::Values      ? "values"
           : kind == LoopProgramKind::NoReverse ? "no_reverse"
                                                : "gradient") +
          " ops=" + std::to_string(prog->m.ops.size()) +
          " kernel_calls=" + std::to_string(prog->kernel_calls) +
          " native_ops=" + std::to_string(prog->native_ops) +
          " tables=" + (t.mode == LoopTableMode::Tables ? "on" : "off") +
          " fallback=" + (t.fallback ? t.fallback : "none") +
          " data_only_calls=" + std::to_string(t.data_only_calls) +
          " read_sites=" + std::to_string(t.read_sites) +
          " hoisted_sites=" + std::to_string(t.hoisted_sites) +
          " table_doubles=" + std::to_string(t.table_doubles) +
          " hoisted_doubles=" + std::to_string(t.hoisted_doubles) +
          " compacted_loops=" + std::to_string(t.compacted_loops) +
          " skipped_trips=" + std::to_string(t.skipped_trips) +
          " runner=" + runner_->name() + " jit_after_runs=" +
          std::to_string(runner_->compile_after_runs(*prog)));
    }
    slot = std::make_unique<Bound>(std::move(prog), nullptr, p);
    // From now on the gradient program runs the no-reverse forwards.
    if (kind == LoopProgramKind::Gradient)
      bound_[(size_t)LoopProgramKind::NoReverse].reset();
  }
  return *slot;
}

void LoopEngine::forward(KernelCtx& ctx) {
  const StructuredLoop& p = plan_;
  ready_ = nullptr;
  int64_t expected = p.has_target ? 1 : 0;
  for (int s : p.outputs) expected += p.body.slots[(size_t)s].len;
  if (expected != ctx.out.len)
    throw std::logic_error("structured output size mismatch");
  const bool values_only = ctx.eval_state && ctx.eval_state->values_only;
  const bool primal = ctx.eval_state && (ctx.eval_state->values_only ||
                                         ctx.eval_state->no_reverse);
  Bound& B = bind(ctx, values_only ? LoopProgramKind::Values
                       : primal    ? LoopProgramKind::NoReverse
                                   : LoopProgramKind::Gradient);
  const LoopProgram& prog = *B.prog;
  const Module& m = prog.m;
  for (size_t k = 0; k < p.imports.size(); ++k) {
    const auto& in = p.imports[k];
    const auto& bind = prog.imports[k];
    const double* src = ctx.in[in.input].data + in.offset;
    double* dst = bind.param ? B.vals.data() + m.val_offset[B.params[k].v]
                             : B.data.data() + bind.offset;
    std::memcpy(dst, src, (size_t)bind.len * sizeof(double));
  }
  IrFrame& f = B.frame;
  f.tape.reset();
  f.lp = 0.0;
  f.lp_adj = 1.0;
  f.exception = nullptr;
  f.reverse_ready = false;
  f.mode = primal ? 1 : 0;
  f.eval_state = ctx.eval_state ? ctx.eval_state : &B.own_eval;
  const uint32_t fn = primal ? prog.primal_fn : prog.ad.fwd_fn;
  const JitRunner* code = B.jit->on_forward(*runner_, prog);
  if (B.run(*runner_, code, fn) != 0) {
    std::exception_ptr e = f.exception;
    f.exception = nullptr;
    f.tape.reset();
    if (!e) throw std::logic_error("StanLIR loop: failure without exception");
    std::rethrow_exception(e);
  }
  const Function& func = m.functions[fn];
  double* out = ctx.out.data;
  size_t r = 0;
  for (int s : p.outputs) {
    const int64_t len = p.body.slots[(size_t)s].len;
    std::memcpy(out, B.vals.data() + m.val_offset[func.results[r++].v],
                (size_t)len * sizeof(double));
    out += len;
  }
  if (p.has_target) {
    double t = B.vals[(size_t)m.val_offset[func.results[r++].v]];
    if (prog.compensated) {
      const double* st = B.vals.data() + m.val_offset[func.results[r++].v];
      if ((int64_t)st[8] > kPlainSumMax) t = compensated_result(st);
    }
    *out = t;
  }
  if (!primal) {
    last_tape_ = f.tape.f64_top;
    ready_ = &B;
  } else {
    f.tape.reset();
  }
}

void LoopEngine::backward(KernelCtx& ctx) {
  if (!ready_)
    throw std::logic_error(
        "structured reverse has no successful forward state");
  Bound& B = *ready_;
  ready_ = nullptr;
  const StructuredLoop& p = plan_;
  const LoopProgram& prog = *B.prog;
  const Module& m = prog.m;
  const Function& fwd = m.functions[prog.ad.fwd_fn];
  const Function& bwd = m.functions[prog.ad.bwd_fn];
  std::fill(B.adj.begin(), B.adj.end(), 0.0);
  auto cell = [&](ValueId v) -> double* {
    const uint32_t c =
        v.v < bwd.val_to_adj_cell.size() ? bwd.val_to_adj_cell[v.v] : kNone;
    return c == kNone ? nullptr : B.adj.data() + bwd.adj_cell_offset[c];
  };
  auto outer = [&](size_t k) -> double* {
    const auto& in = p.imports[k];
    double* base = ctx.in_adj[in.input].data;
    return base ? base + in.offset : nullptr;
  };
  bool any = false;
  for (size_t k = 0; k < p.imports.size(); ++k) {
    if (!prog.imports[k].param || !outer(k)) continue;
    any = true;
    double* c = cell(B.params[k]);
    if (c && B.seed_params)
      std::memcpy(c, outer(k), (size_t)prog.imports[k].len * sizeof(double));
  }
  if (!any) {
    B.frame.tape.reset();
    return;
  }
  const double* seeds = ctx.out_adj_vec.data;
  if (!seeds && ctx.out.len == 1) seeds = &ctx.out_adj;
  if (!seeds) throw std::logic_error("structured loop backward without seeds");
  size_t r = 0;
  int64_t pos = 0;
  auto seed = [&](ValueId v, int64_t len) {
    if (double* c = cell(v))
      for (int64_t i = 0; i < len; ++i) c[i] += seeds[pos + i];
    pos += len;
  };
  for (int s : p.outputs) seed(fwd.results[r++], p.body.slots[(size_t)s].len);
  if (p.has_target) seed(fwd.results[r++], 1);
  IrFrame& f = B.frame;
  f.lp_adj = 0.0;
  f.mode = 0;
  f.exception = nullptr;
  // Compiled code writes the interpreter's tape, so a Bwd may run natively
  // after an interpreted Fwd when another copy compiled in between.
  if (B.run(*runner_, B.jit->current(), prog.ad.bwd_fn) != 0) {
    std::exception_ptr e = f.exception;
    f.exception = nullptr;
    f.tape.reset();
    if (!e) throw std::logic_error("StanLIR loop: failure without exception");
    std::rethrow_exception(e);
  }
  for (size_t k = 0; k < p.imports.size(); ++k) {
    double* o = outer(k);
    if (!prog.imports[k].param || !o) continue;
    const double* c = cell(B.params[k]);
    if (!c) continue;
    const int64_t len = prog.imports[k].len;
    if (B.seed_params)
      std::memcpy(o, c, (size_t)len * sizeof(double));
    else
      for (int64_t i = 0; i < len; ++i) o[i] += c[i];
  }
}

KernelState* make_stanlir_loop_state(const stanli::Op& op, const Slot*) {
  return new LoopEngine(*static_cast<const StructuredLoop*>(op.udata));
}

namespace {
LoopEngine& require_engine(KernelCtx& ctx) {
  auto* e = static_cast<LoopEngine*>(ctx.state);
  if (!e || !ctx.udata || &e->plan() != ctx.udata)
    throw std::logic_error("structured loop has no bound executor state");
  return *e;
}
}  // namespace

void stanlir_loop_forward(KernelCtx& ctx) { require_engine(ctx).forward(ctx); }
void stanlir_loop_backward(KernelCtx& ctx) {
  require_engine(ctx).backward(ctx);
}

}  // namespace ir
}  // namespace stanli
