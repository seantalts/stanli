// Single-source-of-truth 64-lane SIMD eligibility and tile planner for
// forward kForBlock loops. The interpreter and the JIT (natively and in
// WebAssembly) both read it, so they agree on which loops run in blocks and
// give the same bits.

#include "stanli/stanlir_block_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "stanli/stanlir_jit_runner.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace stanli {
namespace ir {

namespace {

// Whether the CPU rounds natively (floor, ceil, trunc): SSE4.1 on x86-64,
// always true elsewhere.
bool cpu_has_native_round() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__SSE4_1__)
  return true;
#elif defined(_MSC_VER)
  int info[4] = {0, 0, 0, 0};
  __cpuid(info, 1);
  return (info[2] & (1 << 19)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
  static const bool has_sse41 = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("sse4.1") != 0;
  }();
  return has_sse41;
#else
  return false;
#endif
#else
  return true;
#endif
}

// A map from ValueId to T that reads `def` for a value that it does not
// hold. The planner keeps its per-value facts here, not in vectors sized to
// the module, so that planning one loop body costs time in the size of the
// body. A function with thousands of inlined block loops would otherwise
// clear arrays the size of the module once per loop.
#if defined(__GNUC__) || defined(__clang__)
#define STANLI_BP_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define STANLI_BP_NOINLINE __declspec(noinline)
#else
#define STANLI_BP_NOINLINE
#endif

// Non-templated open-addressed uint32_t -> uint32_t slot index backing
// ValMap<T>, avoiding one libc++ __hash_table instantiation per value type
// while keeping per-loop-body memory proportional to touched values.
class DenseIndex {
 public:
  static constexpr uint32_t kEmpty = UINT32_MAX;

  STANLI_BP_NOINLINE int32_t find(uint32_t k) const {
    if (keys_.empty()) return -1;
    const size_t i = probe(keys_, k);
    return keys_[i] == kEmpty ? -1 : (int32_t)vals_[i];
  }

  STANLI_BP_NOINLINE uint32_t get_or_insert(uint32_t k, uint32_t next_idx,
                                            bool* inserted) {
    if (keys_.empty())
      rehash(16);
    else if ((count_ + 1) * 2 > keys_.size())
      rehash(keys_.size() * 2);
    const size_t i = probe(keys_, k);
    if (keys_[i] != kEmpty) {
      *inserted = false;
      return vals_[i];
    }
    keys_[i] = k;
    vals_[i] = next_idx;
    ++count_;
    *inserted = true;
    return next_idx;
  }

  void clear() {
    if (count_ == 0) return;
    std::fill(keys_.begin(), keys_.end(), kEmpty);
    count_ = 0;
  }

 private:
  static size_t probe(const std::vector<uint32_t>& keys, uint32_t k) {
    const size_t mask = keys.size() - 1;
    size_t i = mix(k) & mask;
    while (keys[i] != kEmpty && keys[i] != k) i = (i + 1) & mask;
    return i;
  }

  static size_t mix(uint32_t k) {
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    k *= 0x846ca68bu;
    k ^= k >> 16;
    return k;
  }

  STANLI_BP_NOINLINE void rehash(size_t new_cap) {
    std::vector<uint32_t> nk(new_cap, kEmpty);
    std::vector<uint32_t> nv(new_cap, 0);
    for (size_t s = 0; s < keys_.size(); ++s) {
      if (keys_[s] == kEmpty) continue;
      const size_t i = probe(nk, keys_[s]);
      nk[i] = keys_[s];
      nv[i] = vals_[s];
    }
    keys_.swap(nk);
    vals_.swap(nv);
  }

  std::vector<uint32_t> keys_;
  std::vector<uint32_t> vals_;
  size_t count_ = 0;
};

#undef STANLI_BP_NOINLINE

template <class T>
class ValMap {
 public:
  explicit ValMap(T def = T{}) : def_(std::move(def)) {}
  T& operator[](uint32_t v) {
    bool inserted = false;
    const uint32_t idx =
        index_.get_or_insert(v, (uint32_t)vals_.size(), &inserted);
    if (inserted) vals_.push_back(def_);
    return vals_[idx];
  }
  const T& operator[](uint32_t v) const {
    const T* p = find(v);
    return p ? *p : def_;
  }
  T* find(uint32_t v) { return const_cast<T*>(std::as_const(*this).find(v)); }
  const T* find(uint32_t v) const {
    const int32_t idx = index_.find(v);
    return idx < 0 ? nullptr : &vals_[(size_t)idx];
  }
  void clear() {
    index_.clear();
    vals_.clear();
  }

 private:
  T def_;
  DenseIndex index_;
  std::vector<T> vals_;
};

template <class Fn>
void walk_regions(const Module& m, RegionId root, Fn&& visit) {
  std::vector<RegionId> stack{root};
  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    for (OpId oi : m.region(r).ops) {
      const Op x = m.op(oi);
      visit(oi, x);
      for (int k = 0; k < x.n_regions; ++k) stack.push_back(x.region_id(k));
    }
  }
}

template <class T>
bool contains(const std::vector<T>& v, const T& x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

void sort_unique(std::vector<uint32_t>& v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

int64_t fn_adj_offset(const Module& m, const Function& fn, ValueId v) {
  constexpr int64_t kNo = std::numeric_limits<int64_t>::min();
  if (v.v >= fn.val_to_adj_cell.size() || fn.val_to_adj_cell[v.v] == kNone)
    return kNo;
  const uint32_t c = fn.val_to_adj_cell[v.v];
  if (c >= fn.adj_cell_offset.size()) return kNo;
  const int64_t at = fn.adj_cell_offset[c];
  if (at < 0 || at + m.types[v.v].storage_doubles() > fn.n_adj) return kNo;
  return at;
}

}  // namespace

FnConsts collect_fn_consts(const Module& m, const Function& fn) {
  FnConsts c;
  if (fn.body.v >= m.regions.size()) return c;
  for (OpId oi : m.region(fn.body).ops) {
    const Op x = m.op(oi);
    if (x.kind == OpKind::Const && x.n_out == 1)
      c.top_level.insert(m.out(x, 0).v);
  }
  struct ForBounds {
    uint32_t body_reg, lo, hi;
  };
  std::vector<ForBounds> fors;
  walk_regions(m, fn.body, [&](OpId, const Op& x) {
    if (x.kind == OpKind::Const && x.n_out == 1 && x.aux < m.pool.size())
      c.vals[m.out(x, 0).v] = m.pool[x.aux];
    else if (x.kind == OpKind::For && x.n_regions == 1 && x.n_in >= 2 &&
             !(x.law & kForReverse))
      fors.push_back({x.first_region, m.in(x, 0).v, m.in(x, 1).v});
  });
  for (const ForBounds& fb : fors) {
    if (!(c.vals.count(fb.lo) && c.vals.count(fb.hi)))
      c.runtime_for_bodies.insert(fb.body_reg);
  }
  return c;
}

bool for_only_1d_dyn_loads(const Module& m, const Op& loop) {
  if (loop.kind != OpKind::For || loop.n_regions != 1) return false;
  if (op_has_dyn(m, loop)) return false;
  std::vector<RegionId> stack{loop.region_id(0)};
  while (!stack.empty()) {
    const Region& r = m.region(stack.back());
    stack.pop_back();
    for (ValueId a : r.args)
      if (m.type(a).is_dyn()) return false;
    for (OpId oi : r.ops) {
      const Op& op = m.op(oi);
      if (op.kind == OpKind::DynLoad) {
        if (op.n_in != 2 || op.n_out != 1) return false;
        const Type& bt = m.type(m.in(op, 0));
        const Type& it = m.type(m.in(op, 1));
        const Type& ot = m.type(m.out(op, 0));
        if (!bt.is_dyn() || bt.rank != 1 || it.is_dyn() || it.size() != 1 ||
            it.elem != Elem::I32 || ot.is_dyn() || ot.size() != 1)
          return false;
      } else if (op.kind == OpKind::AdjAccum &&
                 static_cast<AdjMode>(op.sub) == AdjMode::DynLoadPull) {
        if (op.n_in != 4 || op.n_out != 0) return false;
        const Type& bvt = m.type(m.in(op, 0));
        const Type& bpt = m.type(m.in(op, 1));
        const Type& dt = m.type(m.in(op, 2));
        const Type& it = m.type(m.in(op, 3));
        if (!bvt.is_dyn() || bvt.rank != 1 || !bpt.is_dyn() || bpt.rank != 1 ||
            dt.is_dyn() || dt.size() != 1 || it.is_dyn() || it.size() != 1 ||
            it.elem != Elem::I32)
          return false;
      } else if (op_has_dyn(m, op)) {
        return false;
      }
      for (int k = 0; k < op.n_regions; ++k) {
        const RegionId sub = op.region_id(k);
        if (sub.valid()) stack.push_back(sub);
      }
    }
  }
  return true;
}

bool plan_block_loop(const Module& m, const Function& fn, uint32_t body_reg,
                     BlockLoopPlan* out, const FnConsts* consts) {
  constexpr int64_t kNo = std::numeric_limits<int64_t>::min();
  if (body_reg >= m.regions.size()) return false;
  const Region& body = m.regions[body_reg];
  if (body.ops.empty() || body.args.size() != 1) return false;
  const ValueId iv_val = body.args[0];
  const auto len = [&](ValueId v) { return (int64_t)m.types[v.v].size(); };
  if (len(iv_val) != 1) return false;

  const auto adj_offset = [&](ValueId v) { return fn_adj_offset(m, fn, v); };
  const auto has_c = [&](ValueId v) { return adj_offset(v) != kNo; };
  const auto comp_offset = [&](ValueId v) -> int64_t {
    if (!has_c(v) || fn.comp_cell.empty()) return kNo;
    const uint32_t ci = fn.val_to_adj_cell[v.v];
    if (ci >= fn.comp_cell.size() || fn.comp_cell[ci] == kNone ||
        fn.comp_cell[ci] >= fn.adj_cell_offset.size())
      return kNo;
    return fn.adj_cell_offset[fn.comp_cell[ci]];
  };
  const auto is_nop_yield = [&](const Op& x) {
    return x.kind == OpKind::Yield && x.n_in == 0;
  };
  const auto is_empty = [&](uint32_t r) {
    const auto& rops = m.regions[r].ops;
    return rops.empty() || (rops.size() == 1 && is_nop_yield(m.op(rops[0])));
  };
  const auto is_reject_only = [&](uint32_t r) {
    bool has_rej = false;
    for (OpId oi : m.regions[r].ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Reject)
        has_rej = true;
      else if (x.kind != OpKind::Const && !is_nop_yield(x))
        return false;
    }
    return has_rej;
  };

  BlockLoopPlan plan;
  ValMap<uint8_t> body_vals(0);
  ValMap<uint8_t> defined(0);
  ValMap<int64_t> aff(kNo);
  ValMap<uint8_t> aff_wrapped(0);
  ValMap<int64_t> cint(kNo);
  std::vector<int64_t> cells;

  const auto is_cell = [&](int64_t o) {
    return std::binary_search(cells.begin(), cells.end(), o);
  };
  const auto add_cell = [&](int64_t o) {
    const auto it = std::lower_bound(cells.begin(), cells.end(), o);
    if (it == cells.end() || *it != o) cells.insert(it, o);
  };
  const auto mark_body_val = [&](ValueId v) {
    if (!body_vals[v.v] && ((body_vals[v.v] = 1), out))
      plan.body_vals.push_back(v.v);
  };
  const auto record_affine = [&](ValueId v, int32_t off, bool wrapped) {
    aff[v.v] = (int64_t)off;
    aff_wrapped[v.v] = wrapped ? 1 : 0;
    if (out) plan.affine_iv.push_back({v.v, off, wrapped});
  };
  mark_body_val(iv_val);
  record_affine(iv_val, 0, false);

  const auto visit_if_tree = [&](const auto& self, uint32_t reg,
                                 auto&& fn_op) -> bool {
    for (OpId oi : m.regions[reg].ops) {
      const Op x = m.op(oi);
      if (!fn_op(x)) return false;
      if (x.kind == OpKind::If && x.n_regions == 2)
        for (uint32_t r = x.first_region; r < x.first_region + 2; ++r)
          if (!self(self, r, fn_op)) return false;
    }
    return true;
  };
  if (!visit_if_tree(visit_if_tree, body_reg, [&](const Op& x) {
        for (int k = 0; k < x.n_out; ++k) {
          const ValueId y = m.out(x, k);
          if (len(y) != 1) return false;
          defined[y.v] = 1;
          if (has_c(y)) {
            const int64_t off = adj_offset(y);
            if (off == kNo) return false;
            add_cell(off);
          }
        }
        return true;
      }))
    return false;
  if (!visit_if_tree(visit_if_tree, body_reg, [&](const Op& x) {
        if (x.kind == OpKind::AdjZero && x.n_in == 1) {
          const ValueId v = m.in(x, 0);
          const int64_t off = adj_offset(v);
          if (len(v) != 1 || !defined[v.v] || off == kNo) return false;
          add_cell(off);
        }
        if (x.kind == OpKind::AdjRead && x.n_in == 1) {
          const int64_t off = adj_offset(m.in(x, 0));
          if (off == kNo || !is_cell(off)) return false;
        }
        return true;
      }))
    return false;
  if (out) plan.cell_tiles = cells;

  const auto lens = [&](const Op& x, int first, int count) {
    for (int k = first; k < first + count; ++k)
      if (len(m.in(x, k)) != 1) return false;
    return true;
  };
  const auto scalar_io = [&](const Op& x, int ni) {
    return x.n_in == ni && x.n_out == 1 && lens(x, 0, ni);
  };
  const auto safe_cast = [](CastOp c) {
    return c == CastOp::ToF64 || c == CastOp::ToI1;
  };
  const auto has_pair_alias = [&](const Op& x, int n, const bool* act) {
    for (int a = 0; a < n; ++a)
      for (int b = a + 1; b < n; ++b)
        if (act[a] && act[b]) {
          const int64_t oa = adj_offset(m.in(x, a));
          if (oa != kNo && oa == adj_offset(m.in(x, b))) return true;
        }
    return false;
  };

  size_t n_vals = 0;
  const auto check_pure = [&](uint32_t r) {
    const auto& rops = m.regions[r].ops;
    if (rops.empty() || rops.size() > 32) return false;
    for (size_t i = 0; i < rops.size(); ++i) {
      const Op x = m.op(rops[i]);
      if (x.kind == OpKind::Yield) return i + 1 == rops.size();
      if ((x.flags & kMayThrow) || x.n_out != 1 || !lens(x, 0, x.n_in) ||
          len(m.out(x, 0)) != 1)
        return false;
      switch (x.kind) {
        case OpKind::Const:
          if (x.aux >= m.pool.size()) return false;
          mark_body_val(m.out(x, 0));
          continue;
        case OpKind::Unary:
          if (x.n_in != 1 || !(unary_block_inline((UnaryOp)x.sub) ||
                               (UnaryOp)x.sub == UnaryOp::INeg))
            return false;
          break;
        case OpKind::Binary:
          if (x.n_in != 2 || !(binary_block_inline((BinaryOp)x.sub) ||
                               (BinaryOp)x.sub == BinaryOp::IAdd ||
                               (BinaryOp)x.sub == BinaryOp::ISub ||
                               (BinaryOp)x.sub == BinaryOp::IMul))
            return false;
          break;
        case OpKind::Ternary:
          if (x.n_in != 3 || (TernaryOp)x.sub != TernaryOp::Fma ||
              (x.aux & kFmaContracted) == 0)
            return false;
          break;
        case OpKind::Cmp:
          if (x.n_in != 2 || x.sub > (uint16_t)CmpOp::Ne) return false;
          break;
        case OpKind::Select:
          if (x.n_in != 3) return false;
          break;
        case OpKind::Cast:
          // CastOp::ToI32 may throw on NaN/out-of-range, so never
          // speculatively execute it inside a pure If arm.
          if (x.n_in != 1 || !safe_cast((CastOp)x.sub)) return false;
          break;
        default:
          return false;
      }
      mark_body_val(m.out(x, 0));
      ++n_vals;
    }
    return false;
  };

  // An affine offset constant must be an exact i32.
  const auto int_const = [](double c) -> int64_t {
    return (std::isfinite(c) && c == std::trunc(c) &&
            c >= (double)std::numeric_limits<int32_t>::min() &&
            c <= (double)std::numeric_limits<int32_t>::max())
               ? (int64_t)c
               : kNo;
  };

  std::vector<int64_t> shadow_offs;
  std::vector<std::pair<int64_t, int64_t>> comp_first;
  std::vector<std::array<int64_t, 2>> index_ranges;
  size_t work = 0;

  // Outer scatters are deferred until all checks in the block pass (in both
  // the interpreter's commit_deferred and the JIT's deferred scatter commit;
  // inline scatters run only when no_lane_fails() holds). So checks, casts,
  // extracts, and indexed scatters may appear in any order.
  std::optional<FnConsts> own_consts;
  const auto emit_val = [&](ValueId y, bool add_work = true) {
    mark_body_val(y);
    ++n_vals;
    if (add_work) ++work;
  };
  const auto scan_op = [&](const auto& self, OpId oi, uint32_t mask_cond,
                           bool mask_when_true, bool in_active_if) -> bool {
    const Op x = m.op(oi);
    switch (x.kind) {
      case OpKind::Const: {
        if (x.n_out != 1 || x.aux >= m.pool.size()) return false;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        cint[y.v] = int_const(m.pool[x.aux]);
        break;
      }
      case OpKind::Yield:
        if (x.n_in != 0) return false;
        break;
      case OpKind::Unary:
        if ((x.flags & kMayThrow) || !scalar_io(x, 1) ||
            !unary_block_fwd_ok((UnaryOp)x.sub, x.aux))
          return false;
        emit_val(m.out(x, 0));
        break;
      case OpKind::Binary: {
        if ((x.flags & kMayThrow) || !scalar_io(x, 2) ||
            !binary_block_fwd_ok((BinaryOp)x.sub))
          return false;
        const ValueId a = m.in(x, 0), b = m.in(x, 1), y = m.out(x, 0);
        const auto bop = (BinaryOp)x.sub;
        if (bop == BinaryOp::IAdd || bop == BinaryOp::ISub) {
          const bool sub = bop == BinaryOp::ISub;
          const int64_t av = (sub || aff[a.v] != kNo) ? aff[a.v] : aff[b.v];
          const int64_t cv = (sub || aff[a.v] != kNo) ? cint[b.v] : cint[a.v];
          if (av != kNo && cv != kNo) {
            const uint32_t ua = (uint32_t)(int32_t)av;
            const uint32_t uc = (uint32_t)(int32_t)cv;
            record_affine(y, (int32_t)(sub ? ua - uc : ua + uc), true);
          }
        }
        emit_val(y);
        break;
      }
      case OpKind::Ternary: {
        // A contracted Fma, an explicit fma (one rounding; no negation flags),
        // or LogMix.
        const auto top = (TernaryOp)x.sub;
        if (!scalar_io(x, 3)) return false;
        if (top == TernaryOp::Fma) {
          if ((x.aux & kFmaContracted) == 0 && x.aux != 0) return false;
        } else if (top != TernaryOp::LogMix || (x.flags & kMayThrow)) {
          return false;
        }
        emit_val(m.out(x, 0));
        break;
      }
      case OpKind::Cmp:
        if (x.sub > (uint16_t)CmpOp::Ne || !scalar_io(x, 2)) return false;
        emit_val(m.out(x, 0));
        break;
      case OpKind::Select:
        if (!scalar_io(x, 3)) return false;
        emit_val(m.out(x, 0));
        break;
      case OpKind::Cast:
        if (!scalar_io(x, 1)) return false;
        if ((CastOp)x.sub == CastOp::ToI32) {
          if (in_active_if || !cpu_has_native_round()) return false;
        } else if (!safe_cast((CastOp)x.sub)) {
          return false;
        }
        emit_val(m.out(x, 0));
        break;
      case OpKind::Extract: {
        if (x.n_in != 2 || x.n_out != 1) return false;
        const ValueId base = m.in(x, 0), idx = m.in(x, 1);
        if (body_vals[base.v] || len(idx) != 1 ||
            len(base) > std::numeric_limits<int32_t>::max())
          return false;
        if (in_active_if && aff[idx.v] == kNo) return false;
        if (aff[idx.v] != kNo && out)
          plan.contig_checks.push_back(
              {base.v, (int32_t)aff[idx.v], aff_wrapped[idx.v] != 0});
        emit_val(m.out(x, 0));
        break;
      }
      case OpKind::DynLoad: {
        if (x.n_in != 2 || x.n_out != 1) return false;
        const ValueId base = m.in(x, 0), idx = m.in(x, 1);
        const Type& bt = m.type(base);
        if (!bt.is_dyn() || bt.rank != 1 || body_vals[base.v] ||
            len(idx) != 1 || m.type(idx).elem != Elem::I32)
          return false;
        if (in_active_if && aff[idx.v] == kNo) return false;
        if (aff[idx.v] != kNo && out)
          plan.contig_checks.push_back(
              {base.v, (int32_t)aff[idx.v], aff_wrapped[idx.v] != 0, true});
        emit_val(m.out(x, 0));
        break;
      }
      case OpKind::CheckIndex:
        if (in_active_if || !scalar_io(x, 1)) return false;
        emit_val(m.out(x, 0), false);
        break;
      case OpKind::If: {
        // A branch bit pushed per trip is a tape effect that the SIMD
        // schedules do not reproduce.
        if (x.n_in != 1 || x.n_regions != 2 || (x.law & kIfPushBit) ||
            !lens(x, 0, 1))
          return false;
        const uint32_t rt = x.first_region, re = x.first_region + 1;
        if (x.n_out == 0) {
          const bool rt_rej = is_reject_only(rt) && is_empty(re);
          const bool re_rej = is_empty(rt) && is_reject_only(re);
          if (rt_rej || re_rej) {
            if (out) plan.reject_ifs.push_back({oi.v, rt_rej});
          } else if (!in_active_if) {
            // Non-nested active If: tracked with a single uint64_t mask.
            const uint32_t cond_v = m.in(x, 0).v;
            for (int arm = 0; arm < 2; ++arm)
              for (OpId ri : m.regions[rt + (uint32_t)arm].ops)
                if (!self(self, ri, cond_v, arm == 0, true)) return false;
          } else {
            return false;
          }
        } else {
          if (!check_pure(rt) || !check_pure(re)) return false;
          for (int k = 0; k < x.n_out; ++k) mark_body_val(m.out(x, k));
          n_vals += (size_t)x.n_out;
          ++work;
        }
        break;
      }
      case OpKind::TargetAdd: {
        if (x.n_in != 1 || !lens(x, 0, 1)) return false;
        const ValueId v = m.in(x, 0);
        if (out)
          plan.target_adds.push_back(
              {v.v, (x.flags & kCompensated) != 0, mask_cond, mask_when_true});
        ++work;
        break;
      }
      case OpKind::AdjZero: {
        if (x.n_in != 1) return false;
        const ValueId v = m.in(x, 0);
        const int64_t off = adj_offset(v);
        if (off == kNo || !defined[v.v] || !is_cell(off)) return false;
        break;
      }
      case OpKind::AdjRead: {
        if (x.n_in != 1 || x.n_out != 1) return false;
        const int64_t off = adj_offset(m.in(x, 0));
        if (off == kNo || !is_cell(off)) return false;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        ++n_vals;
        break;
      }
      case OpKind::AdjAccum: {
        // An overwriting write (kAdjOverwrite) stores instead of adding; the
        // SIMD schedules only add.
        if (x.flags & kAdjOverwrite) return false;
        ++work;
        const bool comp = (x.flags & kCompensated) != 0;
        const bool is_assign = (AdjMode)x.sub == AdjMode::Assign;
        const auto reg_dst = [&](ValueId d, uint8_t occ) {
          const int64_t off = adj_offset(d);
          if (off == kNo) return false;
          if (is_cell(off)) return defined[d.v] != 0;
          if (is_assign || len(d) != 1) return false;
          if (comp) {
            const int64_t coff = comp_offset(d);
            const auto it =
                std::find_if(comp_first.begin(), comp_first.end(),
                             [&](const auto& s) { return s.first == off; });
            if (it == comp_first.end())
              comp_first.push_back({off, coff});
            else if (it->second != coff)
              return false;
          }
          shadow_offs.push_back(off);
          if (out) plan.shadow_writes.push_back({oi.v, occ, d.v, off, comp});
          return true;
        };
        const auto check_rule_dsts = [&](int n, const bool* act,
                                         bool no_alias) {
          if (no_alias && has_pair_alias(x, n, act)) return false;
          for (int k = 0; k < n; ++k)
            if (act[k] && !reg_dst(m.in(x, k), (uint8_t)k)) return false;
          return true;
        };
        switch ((AdjMode)x.sub) {
          case AdjMode::Whole:
          case AdjMode::Assign:
          case AdjMode::Lp:
          case AdjMode::SelectRoute: {
            const auto mode = (AdjMode)x.sub;
            const int ni = mode == AdjMode::Lp            ? 1
                           : mode == AdjMode::SelectRoute ? 3
                                                          : 2;
            if (x.n_in != ni || !lens(x, 1, ni - 1) || !reg_dst(m.in(x, 0), 0))
              return false;
            break;
          }
          case AdjMode::Index: {
            if (in_active_if || x.n_in != 3) return false;
            // AdjAccum::Index operand order: (dst, val, idx).
            const ValueId d = m.in(x, 0), v = m.in(x, 1), idx = m.in(x, 2);
            const int64_t d_off = adj_offset(d);
            if (d_off == kNo) return false;
            if (len(d) <= 1 || len(d) > std::numeric_limits<int32_t>::max() ||
                len(idx) != 1 || len(v) != 1)
              return false;
            const int64_t c_off = comp ? comp_offset(d) : kNo;
            if (comp &&
                (c_off == kNo || c_off < 0 || c_off + len(d) > fn.n_adj ||
                 (c_off < d_off + len(d) && d_off < c_off + len(d))))
              return false;
            const int64_t a = aff[idx.v];
            if (a != kNo) {
              if (out)
                plan.contig_checks.push_back(
                    {d.v, (int32_t)a, aff_wrapped[idx.v] != 0});
            }
            index_ranges.push_back({d_off, len(d)});
            if (comp) index_ranges.push_back({c_off, len(d)});
            break;
          }
          case AdjMode::DynLoadPull: {
            // Read-only 1D dynamic pullback: (base_v, base_p, dy, idx).
            // Always routed via deferred trip-order commit to remain sound
            // when dynamic views alias.
            if (in_active_if || comp || x.n_in != 4) return false;
            const ValueId bv = m.in(x, 0), bp = m.in(x, 1), dy = m.in(x, 2),
                          idx = m.in(x, 3);
            const Type& bvt = m.type(bv);
            const Type& bpt = m.type(bp);
            if (!bvt.is_dyn() || bvt.rank != 1 || !bpt.is_dyn() ||
                bpt.rank != 1 || body_vals[bp.v] || len(dy) != 1 ||
                len(idx) != 1 || m.type(idx).elem != Elem::I32 ||
                adj_offset(bv) == kNo)
              return false;
            if (aff[idx.v] != kNo && out)
              plan.contig_checks.push_back(
                  {bp.v, (int32_t)aff[idx.v], aff_wrapped[idx.v] != 0, true});
            break;
          }
          case AdjMode::UnaryRule: {
            const auto u = (UnaryOp)(x.aux & 0xFFFFu);
            if (x.n_in < 4 || !unary_block_pb_ok(u, x.aux >> 16) ||
                !lens(x, 1, 3) || !reg_dst(m.in(x, 0), 0))
              return false;
            break;
          }
          case AdjMode::BinaryRule: {
            const auto bop = (BinaryOp)(x.aux & 0xFFFFu);
            const bool act[2] = {((x.aux >> 16) & 1u) != 0,
                                 ((x.aux >> 17) & 1u) != 0};
            if (x.n_in < 6 || !binary_block_pb_ok(bop) || !lens(x, 2, 4) ||
                !check_rule_dsts(
                    2, act,
                    bop == BinaryOp::Div || binary_block_pb_lane_call(bop)))
              return false;
            break;
          }
          case AdjMode::TernaryRule: {
            const auto top = (TernaryOp)(x.aux & 0xFFFFu);
            const bool act[3] = {((x.aux >> 16) & 1u) != 0,
                                 ((x.aux >> 17) & 1u) != 0,
                                 ((x.aux >> 18) & 1u) != 0};
            if (x.n_in < 8 ||
                (top != TernaryOp::Fma && top != TernaryOp::LogMix) ||
                !lens(x, 3, 5) ||
                !check_rule_dsts(3, act, top == TernaryOp::LogMix))
              return false;
            break;
          }
          default:
            return false;
        }
        break;
      }
      default:
        return false;
    }
    return true;
  };
  for (OpId oi : body.ops)
    if (!scan_op(scan_op, oi, kNone, false, false)) return false;

  // An indexed destination may not overlap the body's cells or a shadow.
  // Two indexed destinations may overlap: the engines commit such scatters
  // lane by lane, in trip order (commit_deferred).
  const auto any_in = [&](int64_t lo, int64_t hi, const auto& offs) {
    for (int64_t o : offs)
      if (o >= lo && o < hi) return true;
    return false;
  };
  for (const auto& ir : index_ranges) {
    const int64_t ioff = ir[0], iend = ioff + ir[1];
    if (any_in(ioff, iend, cells) || any_in(ioff, iend, shadow_offs))
      return false;
    for (const auto& cf : comp_first)
      if (cf.second >= ioff && cf.second < iend) return false;
  }
  if (work == 0) return false;

  // Stack budget: value tiles other than the IV, one for the IV, cells,
  // shadows and two scratch tiles, 512 bytes each (<= 512 KiB).
  const size_t n_tiles = n_vals + 1 + cells.size() + shadow_offs.size() + 2;
  if (n_tiles * 512 > 512 * 1024) return false;

  if (out) {
    *out = std::move(plan);
    plan_arm_skips(m, fn, body_reg, out, consts);
  }
  return true;
}

bool match_reduce_loop(const Module& m, OpId loop_oi, ReduceLoopShape* out,
                       const std::vector<OpId>* def_op) {
  const Op loop = m.op(loop_oi);
  if (loop.kind != OpKind::For || loop.n_regions != 1 ||
      (loop.law & (kForReverse | kLoopPushTrip)) || loop.n_out == 0 ||
      loop.n_in != 2 + loop.n_out)
    return false;
  const Region& body = m.region(loop, 0);
  const int nc = loop.n_out;
  if (body.args.size() != (size_t)nc + 1 || body.ops.empty()) return false;
  const Op y = m.op(body.ops.back());
  if (y.kind != OpKind::Yield || y.n_in != nc) return false;
  for (int k = 0; k < nc; ++k)
    if (m.types[m.out(loop, k).v].is_dyn() ||
        m.types[m.in(loop, 2 + k).v].is_dyn())
      return false;
  // The body's own definitions and uses (If arms included).
  ValMap<OpId> def;
  ValMap<std::vector<OpId>> uses;
  walk_regions(m, loop.region_id(0), [&](OpId oi, const Op& x) {
    for (int k = 0; k < x.n_out; ++k) def[m.out(x, k).v] = oi;
    for (int k = 0; k < x.n_in; ++k) uses[m.in(x, k).v].push_back(oi);
  });
  const auto top = [&](ValueId v) -> std::optional<Op> {
    const OpId* it = def.find(v.v);
    if (!it) return std::nullopt;
    for (OpId oi : body.ops)
      if (oi == *it) return m.op(oi);
    return std::nullopt;
  };
  const auto op_of = [&](ValueId v) { return *def.find(v.v); };
  // A Const's value, defined in the body or (def_op) anywhere before it.
  const auto konst = [&](ValueId v) -> std::optional<double> {
    const auto x = top(v);
    const OpId id =
        x ? *def.find(v.v)
          : (def_op && v.v < def_op->size() ? (*def_op)[v.v] : OpId{});
    if (!id.valid() || m.op(id).kind != OpKind::Const ||
        m.types[v.v].is_dyn() || m.types[v.v].size() != 1)
      return std::nullopt;
    return m.pool[m.op(id).aux];
  };
  const auto n_uses = [&](ValueId v) {
    const auto* it = uses.find(v.v);
    return it ? it->size() : size_t{0};
  };
  const auto scalar = [&](ValueId v, Elem e) {
    return !m.types[v.v].is_dyn() && m.types[v.v].size() == 1 &&
           m.types[v.v].elem == e;
  };
  const auto match_op = [&](ValueId v, OpKind k,
                            uint16_t sub) -> std::optional<Op> {
    const auto x = top(v);
    return (x && x->kind == k && x->sub == sub) ? x : std::nullopt;
  };
  const auto konst_eq = [&](ValueId v, double val) {
    const auto c = konst(v);
    return c && *c == val;
  };
  const auto bin = [&](ValueId v, BinaryOp b) -> std::optional<Op> {
    const auto x = match_op(v, OpKind::Binary, (uint16_t)b);
    return (x && x->n_in == 2 && x->law == 0) ? x : std::nullopt;
  };
  const auto other_in = [&](const Op& op, ValueId a, ValueId* out_b) {
    if (m.in(op, 0) == a) return *out_b = m.in(op, 1), true;
    if (m.in(op, 1) == a) return *out_b = m.in(op, 0), true;
    return false;
  };
  const auto is_bin_eq = [&](ValueId v, BinaryOp b, ValueId a0, ValueId a1) {
    const auto op = bin(v, b);
    return op && m.in(*op, 0) == a0 && m.in(*op, 1) == a1;
  };
  ReduceLoopShape shape;
  shape.carries.resize((size_t)nc);
  std::vector<uint8_t> done((size_t)nc, 0);
  std::vector<OpId> red;
  // The compensated TwoSum pair: sum is carried k, comp carried j.
  for (int k = 0; k < nc && nc >= 2; ++k) {
    const ValueId sum = body.args[(size_t)k + 1];
    const auto s_op = bin(m.in(y, k), BinaryOp::Add);
    ValueId term;
    if (!s_op || !scalar(sum, Elem::F64) || n_uses(sum) != 3 ||
        !other_in(*s_op, sum, &term))
      continue;
    const ValueId s = m.in(y, k);
    // comp' = comp + Select(|s| < inf, e, 0) for some carried j.
    for (int j = 0; j < nc; ++j) {
      if (j == k || done[(size_t)j]) continue;
      const ValueId comp = body.args[(size_t)j + 1];
      const auto c_op = bin(m.in(y, j), BinaryOp::Add);
      ValueId es;
      if (!c_op || !scalar(comp, Elem::F64) || n_uses(comp) != 1 ||
          !other_in(*c_op, comp, &es))
        continue;
      const auto es_op = match_op(es, OpKind::Select, 0);
      if (!es_op || !konst_eq(m.in(*es_op, 2), 0.0)) continue;
      const auto fin =
          match_op(m.in(*es_op, 0), OpKind::Cmp, (uint16_t)CmpOp::Lt);
      if (!fin ||
          !konst_eq(m.in(*fin, 1), std::numeric_limits<double>::infinity()))
        continue;
      const auto abs =
          match_op(m.in(*fin, 0), OpKind::Unary, (uint16_t)UnaryOp::Fabs);
      if (!abs || m.in(*abs, 0) != s) continue;
      // e = (sum - (s - v)) + (term - v), v = s - sum.
      const ValueId e = m.in(*es_op, 1);
      const auto e_op = bin(e, BinaryOp::Add);
      if (!e_op) continue;
      bool ok = false;
      ValueId lv, rv, vv, svv;
      for (int side = 0; side < 2 && !ok; ++side) {
        lv = m.in(*e_op, side);
        rv = m.in(*e_op, 1 - side);
        const auto l_op = bin(lv, BinaryOp::Sub), r_op = bin(rv, BinaryOp::Sub);
        if (!l_op || !r_op || m.in(*l_op, 0) != sum || m.in(*r_op, 0) != term)
          continue;
        vv = m.in(*r_op, 1);
        svv = m.in(*l_op, 1);
        ok = is_bin_eq(vv, BinaryOp::Sub, s, sum) &&
             is_bin_eq(svv, BinaryOp::Sub, s, vv);
      }
      if (!ok) continue;
      // The step's values feed only the step and the Yield.
      const ValueId step[] = {s,  vv,        svv,           lv,
                              rv, e,         m.in(*fin, 0), m.in(*es_op, 0),
                              es, m.in(y, j)};
      std::vector<OpId> ops;
      for (ValueId v : step) ops.push_back(op_of(v));
      bool closed = true;
      for (ValueId v : step)
        for (OpId u : uses[v.v])
          if (u != body.ops.back() && !contains(ops, u)) closed = false;
      if (!closed) continue;
      shape.carries[(size_t)k] = {ReduceCarry::kTwoSumSum, term};
      shape.carries[(size_t)j] = {ReduceCarry::kTwoSumComp, term};
      done[(size_t)k] = done[(size_t)j] = 1;
      red.insert(red.end(), ops.begin(), ops.end());
      break;
    }
  }
  for (int k = 0; k < nc; ++k) {
    if (done[(size_t)k]) continue;
    const ValueId a = body.args[(size_t)k + 1];
    const ValueId yv = m.in(y, k);
    if (m.types[a.v].is_dyn() || m.types[a.v].size() > 1) {
      // v = Insert(v, iv, term): the trip's own element.
      const auto ins = top(yv);
      if (!ins || ins->kind != OpKind::Insert || ins->n_in != 3 ||
          ins->law != 0 || m.types[a.v].elem != Elem::F64 ||
          m.in(*ins, 0) != a || m.in(*ins, 1) != body.args[0] ||
          n_uses(a) != 1 || n_uses(yv) != 1)
        return false;
      const ValueId term = m.in(*ins, 2);
      if (!scalar(term, Elem::F64)) return false;
      shape.carries[(size_t)k] = {ReduceCarry::kMap, term};
      red.push_back(op_of(yv));
      continue;
    }
    const bool is_or = scalar(a, Elem::I1);
    if (!is_or && !scalar(a, Elem::F64)) return false;
    const auto op = bin(yv, is_or ? BinaryOp::Or : BinaryOp::Add);
    ValueId term;
    if (!op || n_uses(a) != 1 || n_uses(yv) != 1 || !other_in(*op, a, &term) ||
        m.types[term.v].size() != 1)
      return false;
    shape.carries[(size_t)k] = {is_or ? ReduceCarry::kOr : ReduceCarry::kSum,
                                term};
    red.push_back(op_of(yv));
  }
  // A term may not read a carried value (through the reduction only).
  for (int k = 0; k < nc; ++k)
    for (OpId u : uses[body.args[(size_t)k + 1].v])
      if (!contains(red, u)) return false;
  if (out) {
    shape.reduction_ops = std::move(red);
    *out = std::move(shape);
  }
  return true;
}

namespace {

// What a lane value is known to be while a guard holds (plan_arm_skips).
// `finite` lists the loop invariants that the fact assumes are finite.
struct ArmFact {
  enum Kind : uint8_t { kUnknown, kFinite, kZero, kExact };
  Kind kind = kUnknown;
  double k = 0.0;  // kExact
  std::vector<uint32_t> finite;

  bool is_finite() const {
    return kind == kFinite || kind == kZero ||
           (kind == kExact && std::isfinite(k));
  }
  bool is_zero() const { return kind == kZero || (kind == kExact && k == 0.0); }
};

ArmFact arm_fact(ArmFact::Kind kind, double k = 0.0) { return {kind, k, {}}; }

// r, also assuming what a and b assume.
ArmFact arm_with(ArmFact r, const ArmFact& a, const ArmFact& b) {
  if (r.kind == ArmFact::kUnknown) return ArmFact{};
  r.finite.insert(r.finite.end(), a.finite.begin(), a.finite.end());
  r.finite.insert(r.finite.end(), b.finite.begin(), b.finite.end());
  sort_unique(r.finite);
  return r;
}

bool arm_same_bits(double a, double b) {
  return std::memcmp(&a, &b, sizeof a) == 0;
}

ArmFact arm_neg(ArmFact a) {
  if (a.kind == ArmFact::kExact) a.k = -a.k;
  return a;
}

ArmFact arm_mul(const ArmFact& a, const ArmFact& b) {
  if (a.kind == ArmFact::kExact && b.kind == ArmFact::kExact)
    return arm_with(arm_fact(ArmFact::kExact, a.k * b.k), a, b);
  return ((a.is_zero() && b.is_finite()) || (b.is_zero() && a.is_finite()))
             ? arm_with(arm_fact(ArmFact::kZero), a, b)
             : ArmFact{};
}

// a + b, or a - b when `sub`.
ArmFact arm_add(const ArmFact& a, const ArmFact& b, bool sub) {
  if (a.kind == ArmFact::kExact && b.kind == ArmFact::kExact)
    return arm_with(arm_fact(ArmFact::kExact, sub ? a.k - b.k : a.k + b.k), a,
                    b);
  // x + -0.0 and x - +0.0 are x for every x, NaN included.
  if (b.kind == ArmFact::kExact && b.k == 0.0 && std::signbit(b.k) != sub)
    return arm_with(a, a, b);
  if (!sub && a.kind == ArmFact::kExact && a.k == 0.0 && std::signbit(a.k))
    return arm_with(b, a, b);
  if (a.is_zero() && b.is_zero())
    return arm_with(arm_fact(ArmFact::kZero), a, b);
  return ((a.is_zero() && b.is_finite()) || (b.is_zero() && a.is_finite()))
             ? arm_with(arm_fact(ArmFact::kFinite), a, b)
             : ArmFact{};
}

ArmFact arm_join(const ArmFact& a, const ArmFact& b) {
  if (a.kind == ArmFact::kExact && b.kind == ArmFact::kExact &&
      arm_same_bits(a.k, b.k))
    return arm_with(a, a, b);
  if (a.is_zero() && b.is_zero())
    return arm_with(arm_fact(ArmFact::kZero), a, b);
  return (a.is_finite() && b.is_finite())
             ? arm_with(arm_fact(ArmFact::kFinite), a, b)
             : ArmFact{};
}

class ArmAnalysis {
 public:
  template <class Fn>
  void for_each_if_op(const Op& x, Fn&& fn) const {
    for (int a = 0; a < x.n_regions; ++a)
      for (OpId roi : m_.region(x.region_id(a)).ops) fn(m_.op(roi));
  }

  ArmAnalysis(const Module& m, const Function& fn, const Region& body,
              const BlockLoopPlan& plan, const FnConsts& consts)
      : m_(m), fn_(fn), body_(body), plan_(plan), consts_(consts) {
    for (size_t i = 0; i < body.ops.size(); ++i) {
      const Op x = m.op(body.ops[i]);
      for (int k = 0; k < x.n_out; ++k) def_pos_[m.out(x, k).v] = (int64_t)i;
      if (x.kind == OpKind::If)
        for_each_if_op(x, [&](const Op& y) {
          for (int k = 0; k < y.n_out; ++k)
            def_pos_[m.out(y, k).v] = (int64_t)i;
        });
    }
  }

  int64_t def_pos(ValueId v) const { return def_pos_[v.v]; }
  bool is_inf_const(ValueId v) const {
    const auto it = consts_.vals.find(v.v);
    return it != consts_.vals.end() && std::isinf(it->second);
  }

  // The body-local cell (an index into plan.cell_tiles) of v's adjoint, or
  // -1 for a shadow.
  int64_t cell_of(ValueId v) const {
    const int64_t off = fn_adj_offset(m_, fn_, v);
    if (off == std::numeric_limits<int64_t>::min()) return -1;
    const auto& ct = plan_.cell_tiles;
    const auto it = std::lower_bound(ct.begin(), ct.end(), off);
    return (it == ct.end() || *it != off) ? -1 : it - ct.begin();
  }

  // The values that x reads, not counting the cells that it writes.
  void reads(const Op& x, std::vector<ValueId>& r) const {
    r.clear();
    switch (x.kind) {
      case OpKind::AdjZero:
      case OpKind::AdjRead:
        return;
      case OpKind::AdjAccum: {
        const auto mode = (AdjMode)x.sub;
        const int first = mode == AdjMode::BinaryRule    ? 2
                          : mode == AdjMode::TernaryRule ? 3
                                                         : 1;
        for (int k = first; k < x.n_in; ++k) r.push_back(m_.in(x, k));
        return;
      }
      case OpKind::Extract:
        r.push_back(m_.in(x, 1));
        return;
      case OpKind::If:
        r.push_back(m_.in(x, 0));
        for_each_if_op(x, [&](const Op& y) {
          for (int k = 0; k < y.n_in; ++k) r.push_back(m_.in(y, k));
        });
        return;
      default:
        for (int k = 0; k < x.n_in; ++k) r.push_back(m_.in(x, k));
        return;
    }
  }

  // Facts about every body value while `cond` is `pol` on every lane.
  void compute_facts(ValueId cond, bool pol) {
    facts_.clear();
    for (OpId oi : body_.ops) {
      const Op x = m_.op(oi);
      if (x.n_out != 1) continue;
      ArmFact r;
      switch (x.kind) {
        case OpKind::Const:
          r = arm_fact(ArmFact::kExact, m_.pool[x.aux]);
          break;
        case OpKind::Select:
          r = m_.in(x, 0) == cond
                  ? fact(m_.in(x, pol ? 1 : 2))
                  : arm_join(fact(m_.in(x, 1)), fact(m_.in(x, 2)));
          break;
        case OpKind::Unary: {
          const ArmFact a = fact(m_.in(x, 0));
          if ((UnaryOp)x.sub == UnaryOp::Neg)
            r = arm_neg(a);
          else if ((UnaryOp)x.sub == UnaryOp::Exp && a.is_zero())
            r = arm_with(arm_fact(ArmFact::kExact, 1.0), a, a);  // exp(+-0)
          break;
        }
        case OpKind::Binary: {
          const ArmFact a = fact(m_.in(x, 0)), b = fact(m_.in(x, 1));
          const auto bo = (BinaryOp)x.sub;
          if (bo == BinaryOp::Mul)
            r = arm_mul(a, b);
          else if (bo == BinaryOp::Add || bo == BinaryOp::Sub)
            r = arm_add(a, b, bo == BinaryOp::Sub);
          break;
        }
        default:
          break;
      }
      facts_[m_.out(x, 0).v] = std::move(r);
    }
  }

  ArmFact fact(ValueId v) const {
    if (def_pos_[v.v] >= 0) return facts_[v.v];
    if (v == body_.args[0]) return arm_fact(ArmFact::kFinite);
    if (const auto it = consts_.vals.find(v.v); it != consts_.vals.end())
      return arm_fact(ArmFact::kExact, it->second);
    return {ArmFact::kFinite, 0.0, {v.v}};
  }

  // What an AdjAccum adds to its destination operand k, onto -0.0: the
  // bits that a shadow tile holds after it (BinaryRule and TernaryRule as
  // binary_pullback_of and the block's AccTernary compute them).
  ArmFact contribution(const Op& x, int k) const {
    switch ((AdjMode)x.sub) {
      case AdjMode::Whole:
        return fact(m_.in(x, 1));
      case AdjMode::BinaryRule: {
        const ArmFact a = fact(m_.in(x, 2)), b = fact(m_.in(x, 3)),
                      t = fact(m_.in(x, 5));
        switch ((BinaryOp)(x.aux & 0xFFFFu)) {
          case BinaryOp::Add:
            return t;
          case BinaryOp::Sub:
            return k == 0 ? t : arm_neg(t);
          case BinaryOp::Mul:
            return arm_mul(t, k == 0 ? b : a);
          default:
            return {};
        }
      }
      case AdjMode::TernaryRule: {
        const ArmFact a = fact(m_.in(x, 3)), b = fact(m_.in(x, 4)),
                      t = fact(m_.in(x, 7));
        if (k == 2) return (x.aux & kRuleNegAddend) ? arm_neg(t) : t;
        const ArmFact p = arm_mul(t, k == 0 ? b : a);
        return (x.aux & kRuleNegProduct) ? arm_neg(p) : p;
      }
      default:
        return {};
    }
  }

  struct Result {
    std::vector<uint8_t> live;  // per body position
    // Per position: the shadow fills of a write that need not run.
    std::vector<uint8_t> fill_mask;
    std::vector<std::array<double, 3>> fill;
    std::vector<uint32_t> finite;  // what the fills assume
  };

  // Backward liveness while `cond` is `pol` on every lane.
  Result liveness(ValueId cond, bool pol) const {
    const size_t n = body_.ops.size();
    Result res;
    std::vector<uint8_t> cell_live(plan_.cell_tiles.size(), 0);
    std::vector<ValueId> rd;
    const auto affine = [&](ValueId v) {
      for (const auto& a : plan_.affine_iv)
        if (a.val == v.v) return true;
      return false;
    };
    const auto cell_is_live = [&](ValueId v) {
      const int64_t c = cell_of(v);
      return c < 0 || cell_live[c];
    };
    // A cell that a live op reads keeps every write to it, even one after
    // the read, so the pass repeats until the live cells settle.
    for (bool again = true; again;) {
      again = false;
      const std::vector<uint8_t> cells_before = cell_live;
      res = Result{};
      res.live.assign(n, 0);
      res.fill_mask.assign(n, 0);
      res.fill.assign(n, {0.0, 0.0, 0.0});
      ValMap<uint8_t> need(0);
      for (size_t i = n; i-- > 0;) {
        const Op x = m_.op(body_.ops[i]);
        bool live = false;
        bool select_on_cond = false;
        switch (x.kind) {
          case OpKind::Const:
          case OpKind::Yield:
            break;
          case OpKind::TargetAdd:
          case OpKind::CheckIndex:
            live = true;
            break;
          case OpKind::If:
            live = x.n_out == 0;
            for (int k = 0; k < x.n_out; ++k) live |= need[m_.out(x, k).v] != 0;
            if (live && x.n_out == 0)
              for_each_if_op(x, [&](const Op& y) {
                if (y.kind == OpKind::AdjRead && y.n_in == 1)
                  if (const int64_t c = cell_of(m_.in(y, 0)); c >= 0)
                    cell_live[c] = 1;
              });
            break;
          case OpKind::Cast:
            live = (CastOp)x.sub == CastOp::ToI32 || need[m_.out(x, 0).v];
            break;
          case OpKind::Extract:
            // An indirect index is checked per lane; an affine one before the
            // block.
            live = !affine(m_.in(x, 1)) || need[m_.out(x, 0).v];
            break;
          case OpKind::AdjZero:
            live = cell_is_live(m_.in(x, 0));
            break;
          case OpKind::AdjRead: {
            live = need[m_.out(x, 0).v] != 0;
            const int64_t c = cell_of(m_.in(x, 0));
            if (live && c >= 0) cell_live[c] = 1;
            if (live && c < 0) return Result{};  // not a planned body
            break;
          }
          case OpKind::AdjAccum: {
            const auto mode = (AdjMode)x.sub;
            if (mode == AdjMode::SelectRoute && m_.in(x, 1) == cond &&
                (x.aux != 0) != pol)
              break;  // adds nothing on these lanes
            if (mode == AdjMode::Index || mode == AdjMode::Assign) {
              live = true;
              break;
            }
            if (mode == AdjMode::SelectRoute || mode == AdjMode::Lp) {
              // Into a shadow these always run (a SelectRoute marks lanes).
              live = cell_is_live(m_.in(x, 0));
              break;
            }
            uint8_t mask = 0;
            std::array<double, 3> fill{0.0, 0.0, 0.0};
            std::vector<uint32_t> fin;
            for (int k = 0; k < 3; ++k) {
              if (k >= x.n_in || !adj_writes(x, k)) continue;
              const int64_t c = cell_of(m_.in(x, k));
              if (c >= 0) {
                live |= cell_live[c] != 0;
                continue;
              }
              const ArmFact f = contribution(x, k);
              if (f.kind != ArmFact::kExact) {
                live = true;
                continue;
              }
              mask |= (uint8_t)(1u << k);
              fill[k] = f.k;
              fin.insert(fin.end(), f.finite.begin(), f.finite.end());
            }
            if (!live && mask) {
              res.fill_mask[i] = mask;
              res.fill[i] = fill;
              res.finite.insert(res.finite.end(), fin.begin(), fin.end());
            }
            break;
          }
          case OpKind::Select:
            live = need[m_.out(x, 0).v] != 0;
            select_on_cond = m_.in(x, 0) == cond;
            break;
          default:
            for (int k = 0; k < x.n_out; ++k) live |= need[m_.out(x, k).v] != 0;
            break;
        }
        if (!live) continue;
        res.live[i] = 1;
        if (select_on_cond) {
          need[cond.v] = 1;
          need[m_.in(x, pol ? 1 : 2).v] = 1;
          continue;
        }
        reads(x, rd);
        for (ValueId v : rd) need[v.v] = 1;
      }
      again = cell_live != cells_before;
    }
    sort_unique(res.finite);
    return res;
  }

 private:
  const Module& m_;
  const Function& fn_;
  const Region& body_;
  const BlockLoopPlan& plan_;
  const FnConsts& consts_;
  ValMap<int64_t> def_pos_{-1};
  ValMap<ArmFact> facts_;
};

}  // namespace

// For each condition c of a Select or a SelectRoute in the body, and each
// polarity p, lists the ops that need not run on lanes where c is p
// everywhere. Liveness runs backward from the ops that have effects: a
// Select on c needs only its taken operand, a SelectRoute on c that is not
// taken adds nothing, a body-local adjoint cell is live only when a live op
// reads it, and a write to a shadow need not run when what it would add is
// known exactly (the plan then holds those bits). Ops that may fail always
// run. Only ops after c's definition are listed, so an engine knows c when
// it reaches them.
void plan_arm_skips(const Module& m, const Function& fn, uint32_t body_reg,
                    BlockLoopPlan* plan, const FnConsts* consts) {
  plan->arm_guards.clear();
  plan->arm_skips.clear();
  const Region& body = m.regions[body_reg];
  std::optional<FnConsts> own;
  if (!consts) consts = &own.emplace(collect_fn_consts(m, fn));
  ArmAnalysis an(m, fn, body, *plan, *consts);

  std::vector<ValueId> conds;
  for (OpId oi : body.ops) {
    const Op x = m.op(oi);
    ValueId c;
    if (x.kind == OpKind::Select && x.n_in == 3)
      c = m.in(x, 0);
    else if (x.kind == OpKind::AdjAccum &&
             (AdjMode)x.sub == AdjMode::SelectRoute && x.n_in == 3)
      c = m.in(x, 1);
    else
      continue;
    if (c == body.args[0]) continue;
    if (!contains(conds, c)) conds.push_back(c);
  }

  struct Cand {
    BlockLoopPlan::ArmGuard guard;
    std::vector<BlockLoopPlan::ArmSkip> skips;  // guard field unset
    size_t work = 0;
  };
  std::vector<Cand> cands;
  for (ValueId c : conds) {
    const int64_t dp = an.def_pos(c);
    // Skip `is_inf(x)` conditions (`Cmp::Eq` against +-inf): the `when_true`
    // arm ("all 64 lanes are +-inf") never fires on finite data, so scanning
    // 64 lanes per block is pure overhead.
    if (dp >= 0) {
      const Op def = m.op(body.ops[(size_t)dp]);
      if (def.kind == OpKind::Cmp && (CmpOp)def.sub == CmpOp::Eq &&
          def.n_in == 2 &&
          (an.is_inf_const(m.in(def, 0)) || an.is_inf_const(m.in(def, 1))))
        continue;
    }
    const size_t after = dp < 0 ? 0 : (size_t)dp + 1;
    for (bool pol : {false, true}) {
      an.compute_facts(c, pol);
      const ArmAnalysis::Result r = an.liveness(c, pol);
      if (r.live.empty()) continue;
      Cand cd{{c.v, pol, r.finite}, {}, 0};
      for (size_t i = after; i < body.ops.size(); ++i) {
        if (r.live[i]) continue;
        const Op x = m.op(body.ops[i]);
        if (x.kind == OpKind::Const || x.kind == OpKind::Yield) continue;
        cd.skips.push_back({body.ops[i].v,
                            0,
                            r.fill_mask[i],
                            {r.fill[i][0], r.fill[i][1], r.fill[i][2]}});
        cd.work += (x.kind != OpKind::AdjZero && x.kind != OpKind::AdjRead);
      }
      if (cd.work > 0) cands.push_back(std::move(cd));
    }
  }
  // At most kMaxArmGuards guards (an engine keeps one bit per guard): the
  // ones that skip the most ops. Sort via plain pair<long long, unsigned int>
  // to reuse the existing std::sort instantiation instead of generating
  // comparator-specific sort code.
  const auto order_by = [](size_t n, auto&& key_of) {
    std::vector<std::pair<long long, unsigned int>> order(n);
    for (size_t i = 0; i < n; ++i)
      order[i] = {key_of(i), static_cast<unsigned int>(i)};
    std::sort(order.begin(), order.end());
    return order;
  };
  auto cand_order = order_by(cands.size(), [&](size_t i) {
    return -static_cast<long long>(cands[i].work);
  });
  if (cand_order.size() > BlockLoopPlan::kMaxArmGuards)
    cand_order.resize(BlockLoopPlan::kMaxArmGuards);
  for (const auto& entry : cand_order) {
    Cand& cd = cands[entry.second];
    const uint32_t g = (uint32_t)plan->arm_guards.size();
    plan->arm_guards.push_back(std::move(cd.guard));
    for (BlockLoopPlan::ArmSkip& s : cd.skips) {
      s.guard = g;
      plan->arm_skips.push_back(s);
    }
  }
  ValMap<uint32_t> pos(0);
  for (size_t i = 0; i < body.ops.size(); ++i) pos[body.ops[i].v] = (uint32_t)i;
  const auto skip_order = order_by(plan->arm_skips.size(), [&](size_t i) {
    return static_cast<long long>(pos[plan->arm_skips[i].op_idx]);
  });
  std::vector<BlockLoopPlan::ArmSkip> sorted_skips;
  sorted_skips.reserve(skip_order.size());
  for (const auto& entry : skip_order)
    sorted_skips.push_back(plan->arm_skips[entry.second]);
  plan->arm_skips = std::move(sorted_skips);
}

bool block_lane_call(const Op& op) {
  if (op.kind == OpKind::Unary)
    return unary_block_lane_call(static_cast<UnaryOp>(op.sub), op.aux);
  return op.kind == OpKind::Binary &&
         binary_block_lane_call(static_cast<BinaryOp>(op.sub));
}

bool block_pullback_lane_call(const Op& op) {
  if (op.kind == OpKind::Unary)
    return unary_block_pb_lane_call(static_cast<UnaryOp>(op.sub), op.aux);
  return op.kind == OpKind::Binary &&
         binary_block_pb_lane_call(static_cast<BinaryOp>(op.sub));
}

template <typename Fn>
void for_each_block_loop(const Module& m, const Function& fn, Fn&& visit) {
  if (fn.body.v >= m.regions.size()) return;
  std::optional<FnConsts> consts;
  walk_regions(m, fn.body, [&](OpId oi, const Op& op) {
    if (op.kind == OpKind::For && (op.law & kForBlock) &&
        !(op.law & (kForReverse | kLoopPushTrip)) && op.n_out == 0 &&
        op.n_regions == 1) {
      if (!consts) consts = collect_fn_consts(m, fn);
      visit(oi, op, *consts);
    }
  });
}

std::vector<BlockLoopPlanEntry> plan_module_block_loops(const Module& m) {
  std::vector<BlockLoopPlanEntry> entries;
  for (uint32_t fi = 0; fi < (uint32_t)m.functions.size(); ++fi) {
    const Function& fn = m.functions[fi];
    for_each_block_loop(m, fn, [&](OpId oi, const Op& op, const FnConsts& c) {
      BlockLoopPlan plan;
      if (plan_block_loop(m, fn, op.first_region, &plan, &c))
        entries.push_back({fi, oi.v, std::move(plan)});
    });
  }
  return entries;
}

bool block_simd_eligible(const Module& m, const Function& fn,
                         uint32_t body_reg) {
  return plan_block_loop(m, fn, body_reg, nullptr);
}

void mark_chunk_reduce_loops(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return;
  const Function& fn = m.functions[fn_idx];
  for_each_block_loop(m, fn, [&](OpId oi, const Op& op, const FnConsts& c) {
    if (plan_block_loop(m, fn, op.first_region, nullptr, &c))
      m.or_op_law(oi, kForChunkReduce);
  });
}

}  // namespace ir
}  // namespace stanli
