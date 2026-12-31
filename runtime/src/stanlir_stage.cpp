// StageMap (stanlir_stage.hpp). One walk of the function's regions, in
// order; the body of each loop is walked again until its carried values'
// stages stop growing (a stage only grows, and it has few values).
#include <stanli/stanlir_stage.hpp>

#include <algorithm>

namespace stanli {
namespace ir {

bool operator<(Stage a, Stage b) {
  return a.depth != b.depth ? a.depth < b.depth : a.kind < b.kind;
}

StageMap::StageMap(const Module& m, uint32_t fn_idx)
    : m_(m),
      kind_(m.types.size(), Stage::Build),
      loops_(m.types.size(), 0),
      loop_at_(m.types.size()),
      owner_(LoopLevel::kCount) {
  for (ValueId p : m.functions[fn_idx].params) kind_[p.v] = Stage::Gradient;
  walk(m.functions[fn_idx].body, 0);
}

Stage StageMap::of(ValueId v) const {
  Stage s;
  if (v.v >= kind_.size()) return s;
  s.kind = (Stage::Kind)kind_[v.v];
  const uint64_t l = loops_[v.v];
  s.depth = l ? (uint16_t)(64 - __builtin_clzll(l)) : 0;
  s.loop = l ? loop_at_[v.v] : OpId{};
  return s;
}

bool StageMap::active(ValueId v) const {
  return v.v < kind_.size() && kind_[v.v] == Stage::Gradient &&
         m_.types[v.v].elem == Elem::F64;
}

bool StageMap::pinned(OpId oi) const {
  const Op o = m_.op(oi);
  return op_is_pinned(o) ||
         (op_traits(o.kind).traits & (kTraitSideEffect | kTraitMayThrow)) != 0;
}

// Raises v's stage to at least (kind, loops); true when it grew.
bool StageMap::set(ValueId v, uint8_t kind, uint64_t loops) {
  const uint8_t k = std::max(kind_[v.v], kind);
  const uint64_t l = loops_[v.v] | loops;
  if (k == kind_[v.v] && l == loops_[v.v]) return false;
  kind_[v.v] = k;
  loops_[v.v] = l;
  loop_at_[v.v] = l ? owner_[(size_t)(63 - __builtin_clzll(l))] : OpId{};
  changed_ = true;
  return true;
}

// Raises `to` to `from`'s stage, without the loop bits in `drop`.
void StageMap::join(ValueId to, ValueId from, uint64_t drop) {
  set(to, kind_[from.v], loops_[from.v] & ~drop);
}

void StageMap::walk(RegionId r, uint16_t depth) {
  for (OpId oi : m_.region(r).ops) op(oi, depth);
}

void StageMap::op(OpId oi, uint16_t depth) {
  const Op o = m_.op(oi);
  switch (o.kind) {
    case OpKind::Const:
      return;
    case OpKind::Arg:
      for (int j = 0; j < o.n_out; ++j) set(m_.out(o, j), Stage::Data, 0);
      return;
    case OpKind::Yield:
      return;
    case OpKind::CustomVjp: {
      // The pullback's arguments are the results' adjoints, new on every
      // gradient (and every trip of the loops around the op).
      const Region& pullback = m_.region(o, 0);
      for (ValueId a : pullback.args)
        set(a, Stage::Gradient, depth ? LoopLevel(depth - 1).through() : 0);
      walk(o.region_id(0), depth);
      break;
    }
    case OpKind::Rng:
      // A draw differs on every call and on every trip of the loops around
      // it.
      for (int j = 0; j < o.n_out; ++j)
        set(m_.out(o, j), Stage::Gradient,
            depth ? LoopLevel(depth - 1).through() : 0);
      break;
    case OpKind::If: {
      for (int k = 0; k < o.n_regions; ++k) walk(o.region_id(k), depth);
      for (int j = 0; j < o.n_out; ++j) {
        join(m_.out(o, j), m_.in(o, 0), 0);
        for (int k = 0; k < o.n_regions; ++k) {
          const Region& arm = m_.region(o, k);
          const Op y = m_.op(arm.ops.back());
          join(m_.out(o, j), m_.in(y, j), 0);
        }
      }
      return;
    }
    case OpKind::For:
    case OpKind::While: {
      // This loop's trips: its level's bit; the loop at depth + 1.
      const LoopLevel level(depth);
      const uint64_t bit = level.bit();
      if (level.index() >= owner_.size()) owner_.resize(level.index() + 1);
      const OpId owner = owner_[level.index()];
      owner_[level.index()] = oi;
      const bool outer_changed = changed_;
      bool any = false;
      const bool is_for = o.kind == OpKind::For;
      const Region& first = m_.region(o, 0);
      // The carried values start as their initial values.
      const int n_bounds = is_for ? 2 : 0;
      const size_t first_carried = is_for ? 1 : 0;
      for (size_t k = first_carried; k < first.args.size(); ++k)
        join(first.args[k], m_.in(o, n_bounds + (int)(k - first_carried)), 0);
      if (is_for) {
        // The induction value: the bounds' stage, varying per trip.
        const ValueId iv = first.args[0];
        join(iv, m_.in(o, 0), 0);
        join(iv, m_.in(o, 1), 0);
        set(iv, Stage::Build, bit);
      }
      for (;;) {
        changed_ = false;
        for (int k = 0; k < o.n_regions; ++k) walk(o.region_id(k), depth + 1);
        if (is_for) {
          // Each trip writes its yield into the carried values; a value
          // that every trip passes on unchanged does not vary.
          const Op y = m_.op(first.ops.back());
          for (size_t k = 1; k < first.args.size(); ++k) {
            const ValueId a = first.args[k], w = m_.in(y, (int)k - 1);
            if (w == a) continue;
            join(a, w, 0);
            set(a, Stage::Build, bit);
          }
        } else {
          // Before: (cond, values...) -> after's args; after -> before's.
          const Region& after = m_.region(o, 1);
          const Op yb = m_.op(first.ops.back());
          const Op ya = m_.op(after.ops.back());
          for (size_t k = 0; k < after.args.size(); ++k) {
            join(after.args[k], m_.in(yb, (int)k + 1), 0);
            set(after.args[k], Stage::Build, bit);
          }
          for (size_t k = 0; k < first.args.size(); ++k) {
            join(first.args[k], m_.in(ya, (int)k), 0);
            set(first.args[k], Stage::Build, bit);
          }
        }
        any = any || changed_;
        if (!changed_) break;
      }
      changed_ = outer_changed || any;
      // The results: what the trips leave and how many there are.
      for (int j = 0; j < o.n_out; ++j) {
        const ValueId out = m_.out(o, j);
        if (is_for) {
          join(out, m_.in(o, 2 + j), bit);
          join(out, first.args[(size_t)j + 1], bit);
          join(out, m_.in(o, 0), 0);
          join(out, m_.in(o, 1), 0);
        } else {
          const Op yb = m_.op(first.ops.back());
          join(out, m_.in(yb, j + 1), bit);
          join(out, m_.in(yb, 0), bit);
        }
      }
      owner_[level.index()] = owner;
      return;
    }
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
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
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::CallKernel:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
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
    case OpKind::Count_:
      break;
  }
  for (int j = 0; j < o.n_out; ++j)
    for (int k = 0; k < o.n_in; ++k) join(m_.out(o, j), m_.in(o, k), 0);
}

}  // namespace ir
}  // namespace stanli
