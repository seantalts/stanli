// Single-source-of-truth 64-lane SIMD eligibility and tile planner for
// forward kForBlock loops. Consumed by both the interpreter (when
// STANLI_HAS_JIT is enabled, for 0-ULP parity with Cranelift) and Cranelift
// (via SLR1's trailing PLN1 section).

#include "stanli/stanlir_block_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

#include "stanli/stanlir_jit_runner.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace stanli {
namespace ir {

namespace {

const BlockCalloutInfo* find_block_callout(OpKind kind, uint16_t sub) {
  for (const auto& info : kBlockCallouts) {
    if (info.op_kind == kind && info.sub == sub) return &info;
  }
  return nullptr;
}

bool unary_has_block_callout(UnaryOp u) {
  return find_block_callout(OpKind::Unary, (uint16_t)u) != nullptr;
}

bool unary_for_block_ok(UnaryOp u, uint32_t aux) {
  const auto* info = find_block_callout(OpKind::Unary, (uint16_t)u);
  if (!info) return false;
  return !info->for_block_req_aux0 || aux == 0;
}

bool binary_has_block_callout(BinaryOp b) {
  return find_block_callout(OpKind::Binary, (uint16_t)b) != nullptr;
}

bool adj_unary_slope_has_block_callout(UnaryOp u) {
  const auto* info = find_block_callout(OpKind::Unary, (uint16_t)u);
  return info != nullptr && info->adj_slope_fn_id >= 0;
}

// Runtime check matching Cranelift's `Target::native_round` in
// rust/stanli_jit/src/lower/mod.rs: SSE4.1 on x86-64, always true elsewhere.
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

}  // namespace

bool plan_block_loop(const Module& m, const Function& fn, uint32_t body_reg,
                     BlockLoopPlan* out) {
  constexpr int64_t kNo = std::numeric_limits<int64_t>::min();
  if (body_reg >= m.regions.size()) return false;
  const Region& body = m.regions[body_reg];
  if (body.ops.empty() || body.ops.size() > 256 || body.args.size() != 1)
    return false;
  const ValueId iv_val = body.args[0];
  const auto len = [&](ValueId v) { return (int64_t)m.types[v.v].size(); };
  if (len(iv_val) != 1) return false;

  const auto has_c = [&](ValueId v) {
    return v.v < fn.val_to_adj_cell.size() && fn.val_to_adj_cell[v.v] != kNone;
  };
  const auto adj_offset = [&](ValueId v) -> int64_t {
    if (!has_c(v)) return kNo;
    const uint32_t c = fn.val_to_adj_cell[v.v];
    if (c >= fn.adj_cell_offset.size()) return kNo;
    const int64_t at = fn.adj_cell_offset[c];
    if (at < 0 || at + len(v) > fn.n_adj) return kNo;
    return at;
  };
  const auto comp_offset = [&](ValueId v) -> int64_t {
    if (!has_c(v) || fn.comp_cell.empty()) return kNo;
    const uint32_t ci = fn.val_to_adj_cell[v.v];
    if (ci >= fn.comp_cell.size()) return kNo;
    const uint32_t ec = fn.comp_cell[ci];
    if (ec == kNone || ec >= fn.adj_cell_offset.size()) return kNo;
    return fn.adj_cell_offset[ec];
  };
  const auto is_empty = [&](uint32_t r) {
    const auto& rops = m.regions[r].ops;
    return rops.empty() ||
           (rops.size() == 1 && m.op(rops[0]).kind == OpKind::Yield &&
            m.op(rops[0]).n_in == 0);
  };
  const auto is_reject_only = [&](uint32_t r) {
    bool has_rej = false;
    for (OpId oi : m.regions[r].ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Reject)
        has_rej = true;
      else if (x.kind == OpKind::Const ||
               (x.kind == OpKind::Yield && x.n_in == 0)) {
      } else {
        return false;
      }
    }
    return has_rej;
  };

  BlockLoopPlan plan;
  const size_t n_types = m.types.size();
  std::vector<uint8_t> body_vals(n_types, 0);
  std::vector<uint8_t> defined(n_types, 0);
  std::vector<int64_t> aff(n_types, kNo);
  std::vector<uint8_t> aff_wrapped(n_types, 0);
  std::vector<int64_t> cint(n_types, kNo);
  std::vector<int64_t> cells;

  const auto is_cell = [&](int64_t off) {
    return std::binary_search(cells.begin(), cells.end(), off);
  };
  const auto add_cell = [&](int64_t off) {
    const auto it = std::lower_bound(cells.begin(), cells.end(), off);
    if (it == cells.end() || *it != off) cells.insert(it, off);
  };
  const auto mark_body_val = [&](ValueId v) {
    if (!body_vals[v.v]) {
      body_vals[v.v] = 1;
      if (out) plan.body_vals.push_back(v.v);
    }
  };
  const auto record_affine = [&](ValueId v, int32_t off, bool wrapped) {
    aff[v.v] = (int64_t)off;
    aff_wrapped[v.v] = wrapped ? 1 : 0;
    if (out) plan.affine_iv.push_back({v.v, off, wrapped});
  };

  mark_body_val(iv_val);
  record_affine(iv_val, 0, false);

  const auto note_outs = [&](const Op& x) {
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
  };
  for (OpId oi : body.ops) {
    const Op x = m.op(oi);
    if (!note_outs(x)) return false;
    if (x.kind == OpKind::If && x.n_regions == 2 && x.n_out > 0)
      for (uint32_t r = x.first_region; r < x.first_region + 2; ++r)
        for (OpId ri : m.regions[r].ops)
          if (!note_outs(m.op(ri))) return false;
  }
  for (OpId oi : body.ops) {
    const Op x = m.op(oi);
    if (x.kind == OpKind::AdjZero && x.n_in == 1) {
      const ValueId v = m.in(x, 0);
      if (len(v) != 1 || !defined[v.v]) return false;
      const int64_t off = adj_offset(v);
      if (off == kNo) return false;
      add_cell(off);
    }
    if (x.kind == OpKind::AdjRead && x.n_in == 1) {
      const int64_t off = adj_offset(m.in(x, 0));
      if (off == kNo || !is_cell(off)) return false;
    }
  }
  if (out) plan.cell_tiles = cells;

  bool iv_used_non_affine = false;
  size_t n_vals = 0;
  const auto check_pure = [&](uint32_t r) {
    const auto& rops = m.regions[r].ops;
    if (rops.empty() || rops.size() > 32) return false;
    for (size_t i = 0; i < rops.size(); ++i) {
      const Op x = m.op(rops[i]);
      for (int k = 0; k < x.n_in; ++k)
        if (m.in(x, k) == iv_val) iv_used_non_affine = true;
      if (x.kind == OpKind::Yield) return i + 1 == rops.size();
      if (x.flags & kMayThrow) return false;
      const auto lens1 = [&] {
        for (int k = 0; k < x.n_in; ++k)
          if (len(m.in(x, k)) != 1) return false;
        for (int k = 0; k < x.n_out; ++k)
          if (len(m.out(x, k)) != 1) return false;
        return true;
      };
      switch (x.kind) {
        case OpKind::Const: {
          if (x.n_out != 1 || !lens1() || x.aux >= m.pool.size()) return false;
          const ValueId y = m.out(x, 0);
          mark_body_val(y);
          if (out) plan.const_vals.push_back({y.v, m.pool[x.aux]});
          continue;
        }
        case OpKind::Unary: {
          const auto u = (UnaryOp)x.sub;
          if (x.n_in != 1 || x.n_out != 1 || !lens1() ||
              (u != UnaryOp::Neg && u != UnaryOp::Fabs && u != UnaryOp::Sqrt &&
               u != UnaryOp::Square && u != UnaryOp::Inv &&
               u != UnaryOp::INeg && u != UnaryOp::Not))
            return false;
          break;
        }
        case OpKind::Binary: {
          const auto b = (BinaryOp)x.sub;
          if (x.n_in != 2 || x.n_out != 1 || !lens1() ||
              (b != BinaryOp::Add && b != BinaryOp::Sub && b != BinaryOp::Mul &&
               b != BinaryOp::Div && b != BinaryOp::IAdd &&
               b != BinaryOp::ISub && b != BinaryOp::IMul &&
               b != BinaryOp::And && b != BinaryOp::Or))
            return false;
          break;
        }
        case OpKind::Ternary:
          if (x.n_in != 3 || x.n_out != 1 || !lens1() ||
              (TernaryOp)x.sub != TernaryOp::Fma ||
              (x.aux & kFmaContracted) == 0)
            return false;
          break;
        case OpKind::Cmp:
          if (x.n_in != 2 || x.n_out != 1 || !lens1() ||
              x.sub > (uint16_t)CmpOp::Ne)
            return false;
          break;
        case OpKind::Select:
          if (x.n_in != 3 || x.n_out != 1 || !lens1()) return false;
          break;
        case OpKind::Cast:
          // CastOp::ToI32 may throw on NaN/out-of-range, so never
          // speculatively execute it inside a pure If arm.
          if (x.n_in != 1 || x.n_out != 1 || !lens1() ||
              ((CastOp)x.sub != CastOp::ToF64 && (CastOp)x.sub != CastOp::ToI1))
            return false;
          break;
        default:
          return false;
      }
      const ValueId y = m.out(x, 0);
      mark_body_val(y);
      if (out) plan.val_tiles.push_back(y.v);
      ++n_vals;
    }
    return false;
  };

  // An affine offset constant must be an exact i32.
  const auto int_const = [](double c) -> int64_t {
    if (std::isfinite(c) && c == std::trunc(c) &&
        c >= (double)std::numeric_limits<int32_t>::min() &&
        c <= (double)std::numeric_limits<int32_t>::max())
      return (int64_t)c;
    return kNo;
  };

  std::vector<int64_t> shadow_offs;
  std::vector<std::pair<int64_t, int64_t>> comp_first;
  std::vector<std::array<int64_t, 3>> index_ranges;
  std::vector<std::pair<uint32_t, int64_t>> checked_idx;
  bool seen_direct_outer = false;
  size_t work = 0;

  const auto lens = [&](const Op& x, int first, int count) {
    for (int k = first; k < first + count; ++k)
      if (len(m.in(x, k)) != 1) return false;
    return true;
  };

  for (OpId oi : body.ops) {
    const Op x = m.op(oi);
    switch (x.kind) {
      case OpKind::Const: {
        if (x.n_out != 1 || x.aux >= m.pool.size()) return false;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        const double cv = m.pool[x.aux];
        cint[y.v] = int_const(cv);
        if (out) plan.const_vals.push_back({y.v, cv});
        break;
      }
      case OpKind::Yield:
        if (x.n_in != 0) return false;
        break;
      case OpKind::Unary: {
        if (x.n_in != 1 || x.n_out != 1 || (x.flags & kMayThrow) ||
            !lens(x, 0, 1))
          return false;
        const auto u = (UnaryOp)x.sub;
        const bool is_inline =
            (u == UnaryOp::Neg || u == UnaryOp::Fabs || u == UnaryOp::Sqrt ||
             u == UnaryOp::Square || u == UnaryOp::Inv || u == UnaryOp::INeg ||
             u == UnaryOp::Not);
        if (!is_inline && !unary_for_block_ok(u, x.aux)) return false;
        if (unary_has_block_callout(u))
          plan.flags |= BlockLoopPlan::kHasBlockCallout;
        if (m.in(x, 0) == iv_val) iv_used_non_affine = true;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::Binary: {
        if (x.n_in != 2 || x.n_out != 1 || (x.flags & kMayThrow) ||
            !lens(x, 0, 2))
          return false;
        const ValueId a = m.in(x, 0), b = m.in(x, 1), y = m.out(x, 0);
        const auto bop = (BinaryOp)x.sub;
        const bool is_callout = binary_has_block_callout(bop);
        if (!is_callout && bop != BinaryOp::Add && bop != BinaryOp::Sub &&
            bop != BinaryOp::Mul && bop != BinaryOp::Div &&
            bop != BinaryOp::IAdd && bop != BinaryOp::ISub &&
            bop != BinaryOp::IMul && bop != BinaryOp::And &&
            bop != BinaryOp::Or)
          return false;
        if (is_callout) plan.flags |= BlockLoopPlan::kHasBlockCallout;
        if (bop == BinaryOp::IAdd && aff[a.v] != kNo && cint[b.v] != kNo) {
          const int32_t off = (int32_t)((uint32_t)(int32_t)aff[a.v] +
                                        (uint32_t)(int32_t)cint[b.v]);
          record_affine(y, off, true);
        } else if (bop == BinaryOp::IAdd && cint[a.v] != kNo &&
                   aff[b.v] != kNo) {
          const int32_t off = (int32_t)((uint32_t)(int32_t)cint[a.v] +
                                        (uint32_t)(int32_t)aff[b.v]);
          record_affine(y, off, true);
        } else if (bop == BinaryOp::ISub && aff[a.v] != kNo &&
                   cint[b.v] != kNo) {
          const int32_t off = (int32_t)((uint32_t)(int32_t)aff[a.v] -
                                        (uint32_t)(int32_t)cint[b.v]);
          record_affine(y, off, true);
        }
        if (a == iv_val || b == iv_val) iv_used_non_affine = true;
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::Ternary: {
        if (x.n_in != 3 || x.n_out != 1 || (TernaryOp)x.sub != TernaryOp::Fma ||
            (x.aux & kFmaContracted) == 0 || !lens(x, 0, 3))
          return false;
        for (int k = 0; k < 3; ++k)
          if (m.in(x, k) == iv_val) iv_used_non_affine = true;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::Cmp: {
        if (x.n_in != 2 || x.n_out != 1 || x.sub > (uint16_t)CmpOp::Ne ||
            !lens(x, 0, 2))
          return false;
        if (m.in(x, 0) == iv_val || m.in(x, 1) == iv_val)
          iv_used_non_affine = true;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::Select: {
        if (x.n_in != 3 || x.n_out != 1 || !lens(x, 0, 3)) return false;
        for (int k = 0; k < 3; ++k)
          if (m.in(x, k) == iv_val) iv_used_non_affine = true;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::Cast: {
        if (x.n_in != 1 || x.n_out != 1) return false;
        if ((CastOp)x.sub == CastOp::ToI32) {
          if (seen_direct_outer || !cpu_has_native_round()) return false;
          plan.flags |=
              BlockLoopPlan::kHasInBodyThrow | BlockLoopPlan::kHasCastToI32;
        }
        if (!lens(x, 0, 1) ||
            ((CastOp)x.sub != CastOp::ToF64 && (CastOp)x.sub != CastOp::ToI1 &&
             (CastOp)x.sub != CastOp::ToI32))
          return false;
        if (m.in(x, 0) == iv_val) iv_used_non_affine = true;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::Extract: {
        if (seen_direct_outer || x.n_in != 2 || x.n_out != 1) return false;
        const ValueId base = m.in(x, 0), idx = m.in(x, 1);
        if (body_vals[base.v] || len(idx) != 1) return false;
        if (len(base) > std::numeric_limits<int32_t>::max()) return false;
        checked_idx.push_back({idx.v, len(base)});
        if (aff[idx.v] != kNo) {
          if (out)
            plan.contig_checks.push_back(
                {base.v, (int32_t)aff[idx.v], aff_wrapped[idx.v] != 0});
        } else {
          plan.flags |= BlockLoopPlan::kHasIndirectExtract;
          if (idx == iv_val) iv_used_non_affine = true;
        }
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::CheckIndex: {
        if (seen_direct_outer || x.n_in != 1 || x.n_out != 1 || !lens(x, 0, 1))
          return false;
        plan.flags |= BlockLoopPlan::kHasCheckIndex;
        if (m.in(x, 0) == iv_val) iv_used_non_affine = true;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        ++n_vals;
        break;
      }
      case OpKind::If: {
        // A branch bit pushed per trip is a tape effect that the SIMD
        // schedules do not reproduce.
        if (x.n_in != 1 || x.n_regions != 2 || (x.law & kIfPushBit) ||
            !lens(x, 0, 1))
          return false;
        if (m.in(x, 0) == iv_val) iv_used_non_affine = true;
        const uint32_t rt = x.first_region, re = x.first_region + 1;
        if (x.n_out == 0) {
          if (seen_direct_outer) return false;
          if (is_reject_only(rt) && is_empty(re)) {
            if (out) plan.reject_ifs.push_back({oi.v, true});
            plan.flags |= BlockLoopPlan::kHasInBodyThrow;
          } else if (is_empty(rt) && is_reject_only(re)) {
            if (out) plan.reject_ifs.push_back({oi.v, false});
            plan.flags |= BlockLoopPlan::kHasInBodyThrow;
          } else {
            return false;
          }
        } else {
          if (!check_pure(rt) || !check_pure(re)) return false;
          for (int k = 0; k < x.n_out; ++k) {
            const ValueId y = m.out(x, k);
            mark_body_val(y);
            if (out) plan.val_tiles.push_back(y.v);
          }
          n_vals += (size_t)x.n_out;
          ++work;
        }
        break;
      }
      case OpKind::TargetAdd: {
        if (x.n_in != 1 || !lens(x, 0, 1)) return false;
        const ValueId v = m.in(x, 0);
        if (v == iv_val) iv_used_non_affine = true;
        if (out)
          plan.target_adds.push_back({v.v, (x.flags & kCompensated) != 0});
        ++work;
        break;
      }
      case OpKind::AdjZero: {
        if (x.n_in != 1) return false;
        const ValueId v = m.in(x, 0);
        const int64_t off = adj_offset(v);
        if (off == kNo || !defined[v.v] || !is_cell(off)) return false;
        plan.flags |= BlockLoopPlan::kUsesAdj;
        break;
      }
      case OpKind::AdjRead: {
        if (x.n_in != 1 || x.n_out != 1) return false;
        const int64_t off = adj_offset(m.in(x, 0));
        if (off == kNo || !is_cell(off)) return false;
        const ValueId y = m.out(x, 0);
        mark_body_val(y);
        if (out) plan.val_tiles.push_back(y.v);
        plan.flags |= BlockLoopPlan::kUsesAdj;
        ++n_vals;
        break;
      }
      case OpKind::AdjAccum: {
        // An overwriting write (kAdjOverwrite) stores instead of adding; the
        // SIMD schedules only add.
        if (x.flags & kAdjOverwrite) return false;
        plan.flags |= BlockLoopPlan::kUsesAdj;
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
        switch ((AdjMode)x.sub) {
          case AdjMode::Whole:
          case AdjMode::Assign:
            if (x.n_in != 2 || !lens(x, 1, 1)) return false;
            if (m.in(x, 1) == iv_val) iv_used_non_affine = true;
            if (!reg_dst(m.in(x, 0), 0)) return false;
            break;
          case AdjMode::Lp:
            if (x.n_in != 1 || !reg_dst(m.in(x, 0), 0)) return false;
            break;
          case AdjMode::SelectRoute:
            if (x.n_in != 3 || !lens(x, 1, 2)) return false;
            if (m.in(x, 1) == iv_val || m.in(x, 2) == iv_val)
              iv_used_non_affine = true;
            if (!reg_dst(m.in(x, 0), 0)) return false;
            break;
          case AdjMode::Index: {
            if (x.n_in != 3 || comp) return false;
            // AdjAccum::Index operand order: (dst, val, idx).
            const ValueId d = m.in(x, 0), v = m.in(x, 1), idx = m.in(x, 2);
            const int64_t d_off = adj_offset(d);
            if (d_off == kNo) return false;
            if (len(d) <= 1 || len(d) > std::numeric_limits<int32_t>::max() ||
                len(idx) != 1 || len(v) != 1)
              return false;
            if (v == iv_val) iv_used_non_affine = true;
            const int64_t a = aff[idx.v];
            if (a != kNo) {
              if (out)
                plan.contig_checks.push_back(
                    {d.v, (int32_t)a, aff_wrapped[idx.v] != 0});
              index_ranges.push_back({d_off, len(d), a});
            } else {
              bool idx_proven = false;
              for (const auto& ci : checked_idx) {
                if (ci.first == idx.v && ci.second <= len(d)) {
                  idx_proven = true;
                  break;
                }
              }
              if (seen_direct_outer && !idx_proven) return false;
              if (idx_proven && out)
                plan.proven_indirect_adj_idx.push_back(oi.v);
              if (idx == iv_val) iv_used_non_affine = true;
              plan.flags |= BlockLoopPlan::kHasIndirectAdjIndex;
              index_ranges.push_back({d_off, len(d), kNo});
            }
            seen_direct_outer = true;
            plan.flags |= BlockLoopPlan::kHasAdjIndex;
            break;
          }
          case AdjMode::UnaryRule: {
            if (x.n_in < 4) return false;
            const auto u = (UnaryOp)(x.aux & 0xFFFFu);
            if (u != UnaryOp::Neg && u != UnaryOp::Exp && u != UnaryOp::Log &&
                u != UnaryOp::Log1p && u != UnaryOp::Log1m &&
                u != UnaryOp::Lgamma && u != UnaryOp::Log1pExp &&
                u != UnaryOp::Sqrt && u != UnaryOp::Square &&
                u != UnaryOp::Inv && u != UnaryOp::Fabs &&
                u != UnaryOp::Floor && u != UnaryOp::Ceil &&
                u != UnaryOp::Trunc && u != UnaryOp::Round &&
                u != UnaryOp::INeg && u != UnaryOp::Not && u != UnaryOp::IAbs)
              return false;
            if (adj_unary_slope_has_block_callout(u))
              plan.flags |= BlockLoopPlan::kHasBlockCallout;
            if (!lens(x, 1, 3)) return false;
            for (int k = 1; k < 4; ++k)
              if (m.in(x, k) == iv_val) iv_used_non_affine = true;
            if (!reg_dst(m.in(x, 0), 0)) return false;
            break;
          }
          case AdjMode::BinaryRule: {
            if (x.n_in < 6) return false;
            const auto bop = (BinaryOp)(x.aux & 0xFFFFu);
            if (bop != BinaryOp::Add && bop != BinaryOp::Sub &&
                bop != BinaryOp::Mul && bop != BinaryOp::Div)
              return false;
            if (!lens(x, 2, 4)) return false;
            for (int k = 2; k < 6; ++k)
              if (m.in(x, k) == iv_val) iv_used_non_affine = true;
            const bool act_a = ((x.aux >> 16) & 1u) != 0;
            const bool act_b = ((x.aux >> 17) & 1u) != 0;
            if (act_a && !reg_dst(m.in(x, 0), 0)) return false;
            if (act_b && !reg_dst(m.in(x, 1), 1)) return false;
            break;
          }
          case AdjMode::TernaryRule: {
            if (x.n_in < 8 || (TernaryOp)(x.aux & 0xFFFFu) != TernaryOp::Fma)
              return false;
            if (!lens(x, 3, 5)) return false;
            for (int k = 3; k < 8; ++k)
              if (m.in(x, k) == iv_val) iv_used_non_affine = true;
            const bool act_a = ((x.aux >> 16) & 1u) != 0;
            const bool act_b = ((x.aux >> 17) & 1u) != 0;
            const bool act_c = ((x.aux >> 18) & 1u) != 0;
            if (act_a && !reg_dst(m.in(x, 0), 0)) return false;
            if (act_b && !reg_dst(m.in(x, 1), 1)) return false;
            if (act_c && !reg_dst(m.in(x, 2), 2)) return false;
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
  }

  // An indexed destination may not overlap the body's cells, a shadow, or
  // another indexed destination at a different effective offset.
  for (size_t a = 0; a < index_ranges.size(); ++a) {
    const int64_t ioff = index_ranges[a][0], iend = ioff + index_ranges[a][1];
    for (int64_t c : cells)
      if (c >= ioff && c < iend) return false;
    for (int64_t s : shadow_offs)
      if (s >= ioff && s < iend) return false;
    for (size_t b = a + 1; b < index_ranges.size(); ++b) {
      const int64_t joff = index_ranges[b][0], jend = joff + index_ranges[b][1];
      if (ioff < jend && joff < iend &&
          (index_ranges[a][2] == kNo || index_ranges[b][2] == kNo ||
           ioff + index_ranges[a][2] != joff + index_ranges[b][2]))
        return false;
    }
  }
  if (work == 0) return false;

  if (out && iv_used_non_affine) plan.val_tiles.push_back(iv_val.v);

  // Stack budget: value tiles other than the IV, one for the IV, cells,
  // shadows and two scratch tiles, 512 bytes each (<= 512 KiB).
  const size_t n_tiles = n_vals + 1 + cells.size() + shadow_offs.size() + 2;
  if (n_tiles * 512 > 512 * 1024) return false;

  if (out) *out = std::move(plan);
  return true;
}

std::vector<BlockLoopPlanEntry> plan_module_block_loops(const Module& m) {
  std::vector<BlockLoopPlanEntry> entries;
  for (uint32_t fi = 0; fi < (uint32_t)m.functions.size(); ++fi) {
    const Function& fn = m.functions[fi];
    if (fn.body.v >= m.regions.size()) continue;
    std::vector<RegionId> stack{fn.body};
    while (!stack.empty()) {
      const RegionId r = stack.back();
      stack.pop_back();
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::For && (op.law & kForBlock) &&
            !(op.law & (kForReverse | kLoopPushTrip)) && op.n_out == 0 &&
            op.n_regions == 1) {
          BlockLoopPlan plan;
          if (plan_block_loop(m, fn, op.first_region, &plan)) {
            entries.push_back({fi, oi.v, std::move(plan)});
          }
        }
        for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      }
    }
  }
  return entries;
}

bool block_simd_eligible(const Module& m, const Function& fn,
                         uint32_t body_reg) {
  return plan_block_loop(m, fn, body_reg, nullptr);
}

void mark_chunk_reduce_loops(Module& m, uint32_t fn_idx) {
  if (!jit_compiled_in()) return;
  if (fn_idx >= m.functions.size()) return;
  const Function& fn = m.functions[fn_idx];
  std::vector<RegionId> stack{fn.body};
  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::For && (op.law & kForBlock) &&
          !(op.law & (kForReverse | kLoopPushTrip)) && op.n_out == 0 &&
          op.n_regions == 1 &&
          plan_block_loop(m, fn, op.first_region, nullptr)) {
        m.or_op_law(oi, kForChunkReduce);
      }
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }
}

}  // namespace ir
}  // namespace stanli
