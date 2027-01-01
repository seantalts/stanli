// StanLIR-Core lowering pass (stanlir_core.hpp).
#include <stanli/stanlir_core.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir_verify.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace ir {

namespace {

KernelFn select_reduce_fwd_kernel(ReduceOp op, uint8_t law, int64_t n) {
  switch (op) {
    case ReduceOp::LogSumExp:
      return n <= kShortLogSumExp ? &reduce_short_lse_fwd_kernel
                                  : &reduce_generic_fwd_kernel;
    case ReduceOp::Sum:
      return (law == 0 && n <= kPlainSumMax) ? &reduce_plain_sum_fwd_kernel
                                             : &reduce_generic_fwd_kernel;
    case ReduceOp::Max:
      return law == 0 ? &reduce_plain_max_fwd_kernel
                      : &reduce_generic_fwd_kernel;
    case ReduceOp::Min:
      return law == 0 ? &reduce_plain_min_fwd_kernel
                      : &reduce_generic_fwd_kernel;
    case ReduceOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad reduction in lower_to_core");
}

KernelFn select_reduce_bwd_kernel(ReduceOp op, int64_t n) {
  switch (op) {
    case ReduceOp::LogSumExp:
      return n <= kShortLogSumExp ? &reduce_short_lse_bwd_kernel
                                  : &reduce_generic_bwd_kernel;
    case ReduceOp::Sum:
      return &reduce_sum_bwd_kernel;
    case ReduceOp::Max:
    case ReduceOp::Min:
      return &reduce_extrema_bwd_kernel;
    case ReduceOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad reduction pullback in lower_to_core");
}

struct FwdKey {
  KernelFn fn;
  uint16_t sub;
  uint8_t law;
  uint32_t aux;
  uint32_t id;
  bool matches(KernelFn f, uint16_t s, uint8_t l, uint32_t a) const {
    return fn == f && sub == s && law == l && aux == a;
  }
};

struct BwdKey {
  KernelFn fn;
  uint32_t reduce_op;
  uint32_t id;
  bool matches(KernelFn f, uint32_t r) const {
    return fn == f && reduce_op == r;
  }
};

}  // namespace

std::vector<OpId> custom_vjp_forward(Module& m, const Op& op) {
  std::vector<OpId> copies;
  for (int k = 0; k < op.n_out; ++k) {
    Op copy;
    copy.kind = OpKind::Copy;
    copy.n_in = 1;
    copy.n_out = 1;
    const ValueId from = m.in(op, static_cast<int>(op.aux) + k);
    const ValueId to = m.out(op, k);
    copy.first_in = static_cast<uint32_t>(m.operands.size());
    m.operands.push_back(from);
    copy.first_out = static_cast<uint32_t>(m.operands.size());
    m.operands.push_back(to);
    copies.push_back(m.add_op(copy));
  }
  return copies;
}

void strip_custom_vjps(Module& m, RegionId root) {
  std::vector<RegionId> stack{root};
  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    const std::vector<OpId> ops = m.region(r).ops;
    std::vector<OpId> kept;
    bool stripped = false;
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::CustomVjp) {
        kept.push_back(oi);
        for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
        continue;
      }
      stripped = true;
      for (OpId copy : custom_vjp_forward(m, op)) kept.push_back(copy);
    }
    if (stripped) m.region(r).ops = std::move(kept);
  }
}

void lower_to_core(Module& m) {
  for (const Function& f : m.functions)
    if (f.body.valid() && f.body.v < m.regions.size())
      strip_custom_vjps(m, f.body);

  std::vector<FwdKey> fwd_sites;
  std::vector<BwdKey> bwd_sites;

  const auto add_site = [&](int n_in, KernelFn fwd, KernelFn bwd,
                            uint8_t adj_mask, uint8_t primal_mask,
                            std::vector<int32_t> idata) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(m.sites.size());
    KernelSite site;
    site.noexcept_call = true;
    site.n_in = n_in;
    site.forward = fwd;
    site.backward = bwd;
    site.may_throw = false;
    site.stateful = false;
    site.adjoint_mask = adj_mask;
    site.primal_read_mask = primal_mask;
    site.scratch_len = 0;
    site.idata = std::move(idata);
    m.sites.push_back(std::move(site));
    return id;
  };

  const auto get_fwd_site = [&](uint16_t sub, uint8_t law, uint32_t aux,
                                int64_t n) -> uint32_t {
    if (sub >= static_cast<uint16_t>(ReduceOp::Count_))
      throw std::logic_error("StanLIR: bad ReduceOp in lower_to_core");
    const KernelFn fn =
        select_reduce_fwd_kernel(static_cast<ReduceOp>(sub), law, n);
    for (const FwdKey& entry : fwd_sites)
      if (entry.matches(fn, sub, law, aux)) return entry.id;
    std::vector<int32_t> idata;
    if (fn == &reduce_generic_fwd_kernel)
      idata = {static_cast<int32_t>(sub), static_cast<int32_t>(law),
               static_cast<int32_t>(aux)};
    const uint32_t id = add_site(1, fn, nullptr, 0, 0, std::move(idata));
    fwd_sites.push_back({fn, sub, law, aux, id});
    return id;
  };

  const auto get_bwd_site = [&](uint32_t reduce_op, int64_t n) -> uint32_t {
    if (reduce_op >= static_cast<uint32_t>(ReduceOp::Count_))
      throw std::logic_error("StanLIR: bad ReduceRule op in lower_to_core");
    const KernelFn fn =
        select_reduce_bwd_kernel(static_cast<ReduceOp>(reduce_op), n);
    for (const BwdKey& entry : bwd_sites)
      if (entry.matches(fn, reduce_op)) return entry.id;
    // Sum's pullback reads only input 1 (seed); Max/Min/LogSumExp read
    // inputs 0 (val_x) and 1 (seed) plus output 0 (val_y).
    const uint8_t pmask =
        reduce_op == static_cast<uint32_t>(ReduceOp::Sum)
            ? static_cast<uint8_t>(1u << 1)
            : static_cast<uint8_t>((1u << 0) | (1u << 1) | (1u << 6));
    std::vector<int32_t> idata;
    if (fn == &reduce_generic_bwd_kernel)
      idata = {static_cast<int32_t>(reduce_op)};
    const uint32_t id = add_site(2, nullptr, fn, 1u, pmask, std::move(idata));
    bwd_sites.push_back({fn, reduce_op, id});
    return id;
  };

  std::vector<uint8_t> visited_reg(m.regions.size(), 0);
  std::vector<uint8_t> visited_op(m.num_ops(), 0);
  std::vector<RegionId> stack;
  for (const Function& f : m.functions) {
    if (f.body.valid() && f.body.v < m.regions.size()) stack.push_back(f.body);
  }

  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    if (visited_reg[r.v]) continue;
    visited_reg[r.v] = 1;

    const std::vector<OpId>& ops = m.regions[r.v].ops;
    for (OpId oi : ops) {
      if (visited_op[oi.v]) continue;
      visited_op[oi.v] = 1;
      const Op op = m.op(oi);
      if (op.kind == OpKind::Copy) {
        const bool is_dyn_copy =
            (op.n_in > 0 && m.type(m.in(op, 0)).is_dyn()) ||
            (op.n_out > 0 && m.type(m.out(op, 0)).is_dyn());
        if (!is_dyn_copy) {
          Op repl = op;
          repl.kind = OpKind::Reshape;
          m.replace_op(oi, repl);
        }
      } else if (op.kind == OpKind::Reduce) {
        if (op.n_in < 1 || op.n_out < 1)
          throw std::logic_error("StanLIR: Reduce needs 1 input and 1 output");
        const int64_t n = m.type(m.in(op, 0)).size();
        const uint32_t site_id = get_fwd_site(op.sub, op.law, op.aux, n);
        Op repl = op;
        repl.kind = OpKind::CallKernel;
        repl.sub = static_cast<uint16_t>(KernelCall::Forward);
        repl.law = 0;
        repl.aux = site_id;
        m.replace_op(oi, repl);
      } else if (op.kind == OpKind::AdjAccum &&
                 static_cast<AdjMode>(op.sub) == AdjMode::ReduceRule) {
        if (op.n_in < 4)
          throw std::logic_error("StanLIR: ReduceRule needs 4 operands");
        const ValueId dst = m.in(op, 0), val_x = m.in(op, 1),
                      val_y = m.in(op, 2), seed = m.in(op, 3);
        const uint32_t site_id = get_bwd_site(op.aux, m.type(dst).size());
        const uint32_t first_in = static_cast<uint32_t>(m.operands.size());
        // orig_in = [dst, seed], val_in = [val_x, seed],
        // orig_out = [seed] (no adjoint cell), val_out = [val_y].
        for (ValueId v : {dst, seed, val_x, seed, seed, val_y})
          m.operands.push_back(v);
        Op repl = op;
        repl.kind = OpKind::CallKernel;
        repl.sub = static_cast<uint16_t>(KernelCall::BackwardRead);
        repl.law = 2;
        repl.n_in = 6;
        repl.n_out = 0;
        repl.first_in = first_in;
        repl.first_out = 0;
        repl.aux = site_id;
        m.replace_op(oi, repl);
      } else if (op_is_control(op.kind)) {
        for (int k = 0; k < op.n_regions; ++k) {
          const RegionId child = op.region_id(k);
          if (child.valid() && child.v < m.regions.size())
            stack.push_back(child);
        }
      }
    }
  }

  // Neutralize unreachable dead ops left in Module::ops_ by earlier passes
  // (e.g. drop_ops), so that no engine ever sees a non-Core op.
  for (uint32_t oi = 0; oi < static_cast<uint32_t>(m.num_ops()); ++oi) {
    if (visited_op[oi]) continue;
    const Op op = m.op(OpId{oi});
    const bool non_core = !op_legal_in(op.kind, kStageCore) ||
                          (op.kind == OpKind::AdjAccum &&
                           static_cast<AdjMode>(op.sub) == AdjMode::ReduceRule);
    if (non_core) {
      Op nop;
      nop.kind = OpKind::Yield;
      m.replace_op(OpId{oi}, nop);
    }
  }

  assert_module_valid(m, IrStage::Core, "lower_to_core");
}

std::vector<int64_t> compute_adj_cell_lengths(const Module& m,
                                              const Function& f) {
  std::vector<int64_t> cell_len(f.n_adj_cells, 0);
  for (size_t v = 0; v < f.val_to_adj_cell.size() && v < m.types.size(); ++v) {
    const uint32_t c = f.val_to_adj_cell[v];
    if (c != kNone && c < f.n_adj_cells)
      cell_len[c] = std::max(cell_len[c], m.types[v].storage_doubles());
  }
  // Compensation cells have no ValueId in val_to_adj_cell; their length equals
  // their partner cell's length.
  for (uint32_t c = 0; c < f.comp_cell.size() && c < f.n_adj_cells; ++c) {
    const uint32_t cc = f.comp_cell[c];
    if (cc != kNone && cc < f.n_adj_cells)
      cell_len[cc] = std::max(cell_len[cc], cell_len[c]);
  }
  return cell_len;
}

AdjOpEffects decode_adj_op_effects(const Module& m, const Function& f,
                                   const std::vector<int64_t>& cell_len,
                                   const Op& op) {
  AdjOpEffects eff;
  auto valid_val = [&](ValueId v) -> bool {
    return v.valid() && v.v < m.types.size();
  };
  auto is_dyn_val = [&](ValueId v) -> bool {
    return valid_val(v) && m.types[v.v].is_dyn();
  };
  auto val_len = [&](ValueId v) -> int64_t {
    return (valid_val(v) && !m.types[v.v].is_dyn()) ? m.types[v.v].size() : -1;
  };
  auto cell_len_of = [&](ValueId v) -> int64_t {
    return valid_val(v) ? m.types[v.v].storage_doubles() : -1;
  };
  auto cell_of = [&](ValueId v) -> uint32_t {
    if (!v.valid() || v.v >= f.val_to_adj_cell.size()) return kNone;
    const uint32_t c = f.val_to_adj_cell[v.v];
    return c < f.n_adj_cells ? c : kNone;
  };
  auto add_comp_read = [&](uint32_t c) {
    if ((op.flags & kCompensated) == 0 || c == kNone || c >= f.comp_cell.size())
      return;
    const uint32_t cc = f.comp_cell[c];
    if (cc != kNone && cc < f.n_adj_cells) eff.reads.push_back(cc);
  };
  auto write_val = [&](ValueId dst, int64_t wlen) {
    const uint32_t c = cell_of(dst);
    if (c != kNone) {
      eff.writes.push_back({c, wlen});
      add_comp_read(c);
    }
  };
  auto distinct_full_writes = [&]() -> bool {
    if (eff.writes.empty()) return false;
    for (size_t i = 0; i < eff.writes.size(); ++i) {
      const uint32_t c = eff.writes[i].cell;
      if (c >= cell_len.size() || eff.writes[i].written_len != cell_len[c])
        return false;
      for (size_t j = 0; j < i; ++j)
        if (eff.writes[j].cell == c) return false;
    }
    return true;
  };

  if (op.kind == OpKind::AdjZero) {
    if ((op.law & kAdjZeroPrefix) != 0) {
      eff.prefix_zero_len = static_cast<int64_t>(op.aux);
      eff.unconditional_overwrite = true;
      eff.can_overwrite = true;
      return eff;
    }
    if (op.n_in >= 1) {
      const ValueId dst = m.in(op, 0);
      const uint32_t c = cell_of(dst);
      if (c != kNone) {
        if (op.n_in == 1 && (op.law & kInsertRun) == 0) {
          eff.writes.push_back({c, cell_len_of(dst)});
          eff.unconditional_overwrite = true;
          eff.can_overwrite =
              (op.flags & kCompensated) == 0 && distinct_full_writes();
        } else {
          // Indexed or run partial zero does not initialize the full cell.
          eff.writes.push_back({c, 0});
        }
      }
    }
    return eff;
  }

  if (op.kind == OpKind::AdjRead) {
    if (op.n_in >= 1) {
      const uint32_t c = cell_of(m.in(op, 0));
      if (c != kNone) eff.reads.push_back(c);
    }
    return eff;
  }

  if (op.kind == OpKind::AdjAccum) {
    const AdjMode mode = static_cast<AdjMode>(op.sub);
    if ((mode == AdjMode::InsertPull ||
         (mode == AdjMode::DynStorePull &&
          (op.law & kDynStorePullFromCell) != 0)) &&
        op.n_in >= 2) {
      const uint32_t xp = cell_of(m.in(op, 1));
      if (xp != kNone) eff.reads.push_back(xp);
    }

    bool mode_ok = false;
    auto rule_writes = [&](int arity) {
      if (op.n_in < 2 * arity + 2) return false;
      const int64_t n = val_len(m.in(op, 2 * arity + 1));
      bool shape_ok = n > 0;
      for (int k = 0; k < arity; ++k) {
        if (((op.aux >> (16 + k)) & 1u) == 0) continue;
        const ValueId dst = m.in(op, k);
        const bool ok = val_len(dst) == n && val_len(m.in(op, arity + k)) == n;
        shape_ok = shape_ok && ok;
        write_val(dst, ok ? n : 0);
      }
      return adj_accum_supports_overwrite(op) && shape_ok;
    };
    switch (mode) {
      case AdjMode::Assign:
        eff.unconditional_overwrite = true;
        if (op.n_in >= 2) {
          const ValueId dst = m.in(op, 0), src = m.in(op, 1);
          if (is_dyn_val(dst) && is_dyn_val(src)) {
            const int64_t ld = cell_len_of(dst);
            mode_ok = ld > 0 && ld == cell_len_of(src);
            write_val(dst, mode_ok ? ld : 0);
          } else if (!is_dyn_val(dst) && !is_dyn_val(src)) {
            const int64_t ld = val_len(dst);
            mode_ok = ld > 0 && ld == val_len(src);
            write_val(dst, mode_ok ? ld : 0);
          } else {
            write_val(dst, 0);
          }
        } else if (op.n_in >= 1) {
          write_val(m.in(op, 0), 0);
        }
        break;
      case AdjMode::Whole:
        if (op.n_in >= 2) {
          const ValueId dst = m.in(op, 0), src = m.in(op, 1);
          if (is_dyn_val(dst) && is_dyn_val(src)) {
            const int64_t ld = cell_len_of(dst);
            mode_ok = ld > 0 && ld == cell_len_of(src);
            write_val(dst, mode_ok ? ld : 0);
          } else if (!is_dyn_val(dst) && !is_dyn_val(src)) {
            const int64_t ld = val_len(dst), ls = val_len(src);
            mode_ok = ld > 0 && ls > 0 && (ld == ls || ld == 1 || ls == 1);
            write_val(dst, mode_ok ? ld : 0);
          } else {
            write_val(dst, 0);
          }
        }
        break;
      case AdjMode::Slice:
        if (op.n_in >= 2) {
          const int64_t ld = val_len(m.in(op, 0)), ls = val_len(m.in(op, 1));
          mode_ok = ld > 0 && static_cast<int64_t>(op.aux) + ld <= ls;
          write_val(m.in(op, 0), mode_ok ? ld : 0);
        }
        break;
      case AdjMode::Lp:
        if (op.n_in >= 1) {
          const int64_t ld = val_len(m.in(op, 0));
          write_val(m.in(op, 0), ld > 0 ? ld : 0);
          mode_ok = ld > 0;
        }
        break;
      case AdjMode::UnaryRule:
        if (op.n_in >= 4) {
          const int64_t ld = val_len(m.in(op, 0)), ls = val_len(m.in(op, 3));
          // UnaryRule writes exactly L(seed) elements.
          write_val(m.in(op, 0), ls > 0 ? ls : 0);
          mode_ok = adj_accum_supports_overwrite(op) && ld > 0 && ls == ld;
        }
        break;
      case AdjMode::BinaryRule:
        mode_ok = rule_writes(2);
        break;
      case AdjMode::TernaryRule:
        mode_ok = rule_writes(3);
        break;
      case AdjMode::Index:
      case AdjMode::Scatter:
      case AdjMode::GatherFrom:
      case AdjMode::InsertPull:
      case AdjMode::SelectRoute:
      case AdjMode::ReduceRule:
      case AdjMode::DynFillPull:
      case AdjMode::DynViewPull:
      case AdjMode::DynLoadPull:
      case AdjMode::DynStorePull:
      case AdjMode::DynSkipIdx:
      case AdjMode::DynGatherPull:
      case AdjMode::DynScatterAddPull:
      case AdjMode::DynScatterAssignPull:
      case AdjMode::DynZeroSlot:
      case AdjMode::DotRule:
      case AdjMode::Count_:
        for (int k = 0; k < op.n_in; ++k)
          if (adj_writes(op, k)) write_val(m.in(op, k), val_len(m.in(op, k)));
        mode_ok = false;
        break;
    }
    eff.can_overwrite =
        mode_ok && (op.flags & kCompensated) == 0 && distinct_full_writes();
    return eff;
  }

  if (op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub)) {
    if (op.aux >= m.sites.size()) return eff;
    const KernelSite& site = m.sites[op.aux];
    const int n = static_cast<int>(op.law);
    if (op.n_in < 2 * n || (op.n_in - 2 * n) % 2 != 0) return eff;
    const int k_out = (op.n_in - 2 * n) / 2;
    for (int j = 0; j < k_out; ++j) {
      const uint32_t c = cell_of(m.in(op, 2 * n + j));
      if (c != kNone) eff.reads.push_back(c);
    }

    const bool is_dens =
        op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardPop) ||
        op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardRead);
    const DensityMode dm = DensityMode::of(site.variant);
    const int64_t out_len = k_out >= 1 ? val_len(m.in(op, 2 * n + k_out)) : -1;
    int64_t primal_lens[6] = {};
    for (int j = 0; j < n && j < 6 && n + j < op.n_in; ++j)
      primal_lens[j] = val_len(m.in(op, n + j));
    bool shape_ok = is_dens || site.adj_overwrite != nullptr;

    for (int k = 0; k < n && k < op.n_in; ++k) {
      if (((site.adjoint_mask >> k) & 1u) == 0) continue;
      if (is_dens && !dm.is_active(k)) continue;
      const ValueId orig = m.in(op, k);
      const uint32_t c = cell_of(orig);
      if (c == kNone) continue;
      const int64_t orig_len = val_len(orig);
      const int64_t primal_len = val_len(m.in(op, n + k));
      int64_t wlen = primal_len;
      bool k_ok = orig_len > 0 && primal_len == orig_len;
      if (!is_dens) {
        k_ok = k_ok && site.adj_overwrite != nullptr &&
               site.adj_overwrite(site.variant, k, orig_len, out_len,
                                  primal_lens, n, &wlen);
      }
      shape_ok = shape_ok && k_ok;
      eff.writes.push_back({c, k_ok ? wlen : 0});
      add_comp_read(c);
    }
    eff.can_overwrite =
        shape_ok && (op.flags & kCompensated) == 0 && distinct_full_writes();
    return eff;
  }

  if (op.kind == OpKind::CallUdf &&
      op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)) {
    if (op.n_in >= 1) {
      const uint32_t c = cell_of(m.in(op, 0));
      if (c != kNone) eff.reads.push_back(c);
    }
    eff.can_overwrite = false;
    return eff;
  }

  if (op.kind == OpKind::CallUdf &&
      op.sub == static_cast<uint16_t>(CallUdfMode::Backward)) {
    if (op.aux < m.functions.size()) {
      const Function& callee = m.functions[op.aux];
      const size_t n_res = callee.results.size();
      for (size_t k = 0; k < n_res && static_cast<int>(k) < op.n_in; ++k) {
        const uint32_t c = cell_of(m.in(op, static_cast<int>(k)));
        if (c != kNone) eff.reads.push_back(c);
      }
      for (size_t k = 0;
           k < callee.params.size() && static_cast<int>(n_res + k) < op.n_in;
           ++k) {
        const uint32_t c = cell_of(m.in(op, static_cast<int>(n_res + k)));
        if (c != kNone) eff.writes.push_back({c, 0});
      }
    }
    eff.can_overwrite = false;
    return eff;
  }

  return eff;
}

namespace {

uint16_t static_op_effects(const Op& op) {
  const uint16_t t = op_traits(op.kind).traits;
  uint16_t eff = kEffNone;
  if (t & kTraitSideEffect) eff |= kEffSideEffect;
  if ((t & kTraitMayThrow) || (op.flags & kMayThrow)) eff |= kEffMayThrow;
  if (t & kTraitWritesAdj) eff |= kEffWritesAdj;
  if (t & kTraitReadsTape) eff |= kEffReadsTape;
  if (t & kTraitNonDet) eff |= kEffNonDet;
  if (op.kind == OpKind::TargetAdd) eff |= kEffTargetAdd;
  if (op.kind == OpKind::Rng) eff |= kEffRng;
  if (op.kind == OpKind::CustomVjp) eff |= kEffCustomVjp;
  return eff;
}

uint32_t call_udf_target_fn(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallUdf) return kNone;
  if (op.sub == static_cast<uint16_t>(CallUdfMode::Forward))
    return op.aux < m.functions.size() ? op.aux : kNone;
  if (op.sub == static_cast<uint16_t>(CallUdfMode::Backward)) {
    if (op.aux >= m.functions.size()) return kNone;
    const uint32_t bwd = m.functions[op.aux].udf_bwd_fn;
    return bwd < m.functions.size() ? bwd : kNone;
  }
  return kNone;
}

void inspect_udf_rec(const Module& m, uint32_t fn_id, bool check_callable,
                     std::vector<uint8_t>& seen_fn,
                     std::vector<uint8_t>& seen_reg, UdfGraphSummary& summary) {
  if (fn_id >= m.functions.size()) {
    summary.has_out_of_range_callee = true;
    return;
  }
  if (seen_fn[fn_id]) return;
  seen_fn[fn_id] = 1;
  const Function& f = m.functions[fn_id];
  if (check_callable && !f.callable_udf) summary.has_non_callable_udf = true;
  if (!f.body.valid() || f.body.v >= m.regions.size()) return;
  std::vector<RegionId> stack{f.body};
  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    if (!r.valid() || r.v >= m.regions.size() || seen_reg[r.v]) continue;
    seen_reg[r.v] = 1;
    for (OpId oi : m.regions[r.v].ops) {
      if (!oi.valid() || oi.v >= m.num_ops()) continue;
      const Op op = m.op(oi);
      summary.effects |= static_op_effects(op);
      if (op.kind == OpKind::CallUdf) {
        const bool is_fwd =
            op.sub == static_cast<uint16_t>(CallUdfMode::Forward);
        const bool is_bwd =
            op.sub == static_cast<uint16_t>(CallUdfMode::Backward);
        if (!is_fwd) summary.has_non_forward_call = true;
        if ((op.law & kCallUdfLp) != 0) summary.has_lp_call = true;
        if ((is_fwd || is_bwd) && op.aux >= m.functions.size()) {
          summary.has_out_of_range_callee = true;
        } else {
          const uint32_t target = call_udf_target_fn(m, op);
          if (target != kNone)
            inspect_udf_rec(m, target, is_fwd, seen_fn, seen_reg, summary);
        }
      }
      for (int k = 0; k < op.n_regions; ++k) {
        const RegionId child = op.region_id(k);
        if (child.valid() && child.v < m.regions.size()) stack.push_back(child);
      }
    }
  }
}

}  // namespace

UdfGraphSummary inspect_udf_graph(const Module& m, uint32_t root_fn) {
  UdfGraphSummary summary;
  if (root_fn >= m.functions.size()) {
    summary.has_out_of_range_callee = true;
    return summary;
  }
  std::vector<uint8_t> seen_fn(m.functions.size(), 0);
  std::vector<uint8_t> seen_reg(m.regions.size(), 0);
  inspect_udf_rec(m, root_fn, /*check_callable=*/true, seen_fn, seen_reg,
                  summary);
  return summary;
}

uint16_t callee_effects(const Module& m, uint32_t fn_id) {
  if (fn_id >= m.functions.size()) return kEffNone;
  return inspect_udf_graph(m, fn_id).effects;
}

uint16_t op_effects(const Module& m, OpId oi) {
  if (!oi.valid() || oi.v >= m.num_ops()) return kEffNone;
  const Op op = m.op(oi);
  uint16_t eff = static_op_effects(op);
  const uint32_t target = call_udf_target_fn(m, op);
  if (target != kNone) eff |= callee_effects(m, target);
  return eff;
}

bool check_block_body_legality(const Module& m, RegionId r,
                               const BlockBodyLegalityOpts& opts,
                               BlockBodyViolation* out) {
  auto fail = [&](RegionId cur, OpId oi, const char* reason) {
    if (out) *out = BlockBodyViolation{cur, oi, reason};
    return false;
  };
  if (!r.valid() || r.v >= m.regions.size())
    return fail(r, {}, "kForBlock For body region out of range");
  std::vector<RegionId> stack{r};
  while (!stack.empty()) {
    const RegionId cur = stack.back();
    stack.pop_back();
    if (!cur.valid() || cur.v >= m.regions.size()) continue;
    for (OpId oi : m.regions[cur.v].ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::For || op.kind == OpKind::While)
        return fail(cur, oi, "kForBlock For body cannot contain nested loop");
      if (op.kind == OpKind::Print || op.kind == OpKind::Rng ||
          op.kind == OpKind::FatalError)
        return fail(
            cur, oi,
            "kForBlock For body cannot contain Print, Rng, or FatalError");
      if (opts.forbid_tape_and_save &&
          (is_tape_op(op.kind) ||
           (op.kind == OpKind::If && (op.law & kIfPushBit) != 0) ||
           (op.kind == OpKind::Insert && (op.law & kInsertSaveOld) != 0)))
        return fail(cur, oi,
                    "kForBlock For body cannot contain tape or save ops");
      if (op.kind == OpKind::CallKernel) {
        if (opts.forbid_non_forward_kernel &&
            op.sub != static_cast<uint16_t>(KernelCall::Forward))
          return fail(cur, oi,
                      "kForBlock For body cannot contain non-forward "
                      "CallKernel");
        if (op.aux < m.sites.size() &&
            (m.sites[op.aux].stateful || m.sites[op.aux].make_state != nullptr))
          return fail(cur, oi,
                      "kForBlock For body cannot contain stateful CallKernel");
      }
      if (opts.check_adj_zero_scalar && op.kind == OpKind::AdjZero) {
        const bool bad_target =
            (op.law & kAdjZeroPrefix) != 0 ||
            (op.n_in >= 1 && (m.types[m.in(op, 0).v].is_dyn() ||
                              m.types[m.in(op, 0).v].size() != 1));
        if (bad_target)
          return fail(cur, oi,
                      "kForBlock For body AdjZero must target scalar cell "
                      "only");
      }
      for (int k = 0; k < op.n_out; ++k) {
        const Type& ot = m.types[m.out(op, k).v];
        if (ot.is_dyn() || ot.size() != 1)
          return fail(cur, oi,
                      "kForBlock For body ops must produce scalar outputs "
                      "only");
      }
      for (int k = 0; k < op.n_regions; ++k) {
        const RegionId child = op.region_id(k);
        if (child.valid() && child.v < m.regions.size()) stack.push_back(child);
      }
    }
  }
  return true;
}

}  // namespace ir
}  // namespace stanli
