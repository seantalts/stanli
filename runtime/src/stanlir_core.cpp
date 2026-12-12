// StanLIR-Core lowering pass (stanlir_core.hpp).
#include <stanli/stanlir_core.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir_verify.hpp>

#include <cstdint>
#include <stdexcept>
#include <unordered_map>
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
  bool operator==(const FwdKey& o) const {
    return fn == o.fn && sub == o.sub && law == o.law && aux == o.aux;
  }
};

struct FwdKeyHash {
  size_t operator()(const FwdKey& k) const noexcept {
    const uint64_t h1 = (static_cast<uint64_t>(k.sub) << 40) |
                        (static_cast<uint64_t>(k.law) << 32) |
                        static_cast<uint64_t>(k.aux);
    const size_t h2 =
        std::hash<const void*>{}(reinterpret_cast<const void*>(k.fn));
    return std::hash<uint64_t>{}(h1) ^ (h2 * 0x9e3779b97f4a7c15ULL);
  }
};

struct BwdKey {
  KernelFn fn;
  uint32_t reduce_op;
  bool operator==(const BwdKey& o) const {
    return fn == o.fn && reduce_op == o.reduce_op;
  }
};

struct BwdKeyHash {
  size_t operator()(const BwdKey& k) const noexcept {
    const size_t h1 =
        std::hash<const void*>{}(reinterpret_cast<const void*>(k.fn));
    return h1 ^ (std::hash<uint32_t>{}(k.reduce_op) * 0x9e3779b97f4a7c15ULL);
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

  std::unordered_map<FwdKey, uint32_t, FwdKeyHash> fwd_sites;
  std::unordered_map<BwdKey, uint32_t, BwdKeyHash> bwd_sites;

  const auto get_fwd_site = [&](uint16_t sub, uint8_t law, uint32_t aux,
                                int64_t n) -> uint32_t {
    if (sub >= static_cast<uint16_t>(ReduceOp::Count_))
      throw std::logic_error("StanLIR: bad ReduceOp in lower_to_core");
    const KernelFn fn =
        select_reduce_fwd_kernel(static_cast<ReduceOp>(sub), law, n);
    const FwdKey key{fn, sub, law, aux};
    const auto it = fwd_sites.find(key);
    if (it != fwd_sites.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(m.sites.size());
    KernelSite site;
    site.opcode = STANLI_JIT_SITE_NOEXCEPT;
    site.n_in = 1;
    site.forward = fn;
    site.backward = nullptr;
    site.may_throw = false;
    site.stateful = false;
    site.adjoint_mask = 0;
    site.scratch_len = 0;
    if (fn == &reduce_generic_fwd_kernel) {
      site.idata = {static_cast<int32_t>(sub), static_cast<int32_t>(law),
                    static_cast<int32_t>(aux)};
    }
    m.sites.push_back(std::move(site));
    fwd_sites.emplace(key, id);
    return id;
  };

  const auto get_bwd_site = [&](uint32_t reduce_op, int64_t n) -> uint32_t {
    if (reduce_op >= static_cast<uint32_t>(ReduceOp::Count_))
      throw std::logic_error("StanLIR: bad ReduceRule op in lower_to_core");
    const KernelFn fn =
        select_reduce_bwd_kernel(static_cast<ReduceOp>(reduce_op), n);
    const BwdKey key{fn, reduce_op};
    const auto it = bwd_sites.find(key);
    if (it != bwd_sites.end()) return it->second;
    const uint32_t id = static_cast<uint32_t>(m.sites.size());
    KernelSite site;
    site.opcode = STANLI_JIT_SITE_NOEXCEPT;
    site.n_in = 2;
    site.forward = nullptr;
    site.backward = fn;
    site.may_throw = false;
    site.stateful = false;
    site.adjoint_mask = 1u;
    // Sum's pullback reads only input 1 (seed); Max/Min/LogSumExp read
    // inputs 0 (val_x) and 1 (seed) plus output 0 (val_y).
    site.primal_read_mask =
        reduce_op == static_cast<uint32_t>(ReduceOp::Sum)
            ? static_cast<uint8_t>(1u << 1)
            : static_cast<uint8_t>((1u << 0) | (1u << 1) | (1u << 6));
    site.scratch_len = 0;
    if (fn == &reduce_generic_bwd_kernel) {
      site.idata = {static_cast<int32_t>(reduce_op)};
    }
    m.sites.push_back(std::move(site));
    bwd_sites.emplace(key, id);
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
      switch (op.kind) {
        case OpKind::Copy: {
          Op repl = op;
          repl.kind = OpKind::Reshape;
          m.replace_op(oi, repl);
          break;
        }
        case OpKind::Reduce: {
          if (op.n_in < 1 || op.n_out < 1)
            throw std::logic_error(
                "StanLIR: Reduce needs 1 input and 1 output");
          const int64_t n = m.type(m.in(op, 0)).size();
          const uint32_t site_id = get_fwd_site(op.sub, op.law, op.aux, n);
          Op repl = op;
          repl.kind = OpKind::CallKernel;
          repl.sub = static_cast<uint16_t>(KernelCall::Forward);
          repl.law = 0;
          repl.aux = site_id;
          m.replace_op(oi, repl);
          break;
        }
        case OpKind::AdjAccum: {
          if (static_cast<AdjMode>(op.sub) == AdjMode::ReduceRule) {
            if (op.n_in < 4)
              throw std::logic_error("StanLIR: ReduceRule needs 4 operands");
            const ValueId dst = m.in(op, 0);
            const ValueId val_x = m.in(op, 1);
            const ValueId val_y = m.in(op, 2);
            const ValueId seed = m.in(op, 3);
            const int64_t n = m.type(dst).size();
            const uint32_t site_id = get_bwd_site(op.aux, n);
            const uint32_t first_in = static_cast<uint32_t>(m.operands.size());
            // orig_in = [dst, seed], val_in = [val_x, seed],
            // orig_out = [seed] (no adjoint cell), val_out = [val_y].
            m.operands.push_back(dst);
            m.operands.push_back(seed);
            m.operands.push_back(val_x);
            m.operands.push_back(seed);
            m.operands.push_back(seed);
            m.operands.push_back(val_y);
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
          }
          break;
        }
        case OpKind::For:
        case OpKind::While:
        case OpKind::If:
          for (int k = 0; k < op.n_regions; ++k) {
            const RegionId child = op.region_id(k);
            if (child.valid() && child.v < m.regions.size())
              stack.push_back(child);
          }
          break;
        case OpKind::Const:
        case OpKind::Arg:
        case OpKind::Unary:
        case OpKind::Binary:
        case OpKind::Ternary:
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
        case OpKind::CallKernel:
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
        case OpKind::AdjZero:
        case OpKind::AdjRead:
        case OpKind::CheckIndex:
        case OpKind::DotRun:
        case OpKind::CustomVjp:  // stripped above
        case OpKind::Count_:
          break;
      }
    }
  }

  // Neutralize unreachable dead ops left in Module::ops_ by earlier passes
  // (e.g. drop_ops) so serialize_slr1 never emits a non-Core op record.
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
      cell_len[c] = std::max(cell_len[c], m.types[v].size());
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
  auto val_len = [&](ValueId v) -> int64_t {
    return valid_val(v) ? m.types[v.v].size() : -1;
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
          eff.writes.push_back({c, val_len(dst)});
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
    if (mode == AdjMode::InsertPull && op.n_in >= 2) {
      const uint32_t xp = cell_of(m.in(op, 1));
      if (xp != kNone) eff.reads.push_back(xp);
    }

    bool mode_ok = false;
    switch (mode) {
      case AdjMode::Assign: {
        eff.unconditional_overwrite = true;
        if (op.n_in >= 2) {
          const ValueId dst = m.in(op, 0);
          const ValueId src = m.in(op, 1);
          const uint32_t c = cell_of(dst);
          const int64_t ld = val_len(dst);
          const int64_t ls = val_len(src);
          const bool shape_ok = ld > 0 && ld == ls;
          if (c != kNone) {
            eff.writes.push_back({c, shape_ok ? ld : 0});
            add_comp_read(c);
          }
          mode_ok = shape_ok;
        } else if (op.n_in >= 1) {
          const uint32_t c = cell_of(m.in(op, 0));
          if (c != kNone) {
            eff.writes.push_back({c, 0});
            add_comp_read(c);
          }
        }
        break;
      }
      case AdjMode::Whole: {
        if (op.n_in >= 2) {
          const ValueId dst = m.in(op, 0);
          const ValueId src = m.in(op, 1);
          const uint32_t c = cell_of(dst);
          const int64_t ld = val_len(dst);
          const int64_t ls = val_len(src);
          const bool shape_ok =
              ld > 0 && ls > 0 && (ld == ls || ld == 1 || ls == 1);
          if (c != kNone) {
            eff.writes.push_back({c, shape_ok ? ld : 0});
            add_comp_read(c);
          }
          mode_ok = shape_ok;
        }
        break;
      }
      case AdjMode::Slice: {
        if (op.n_in >= 2) {
          const ValueId dst = m.in(op, 0);
          const ValueId src = m.in(op, 1);
          const uint32_t c = cell_of(dst);
          const int64_t ld = val_len(dst);
          const int64_t ls = val_len(src);
          const bool shape_ok =
              ld > 0 && static_cast<int64_t>(op.aux) + ld <= ls;
          if (c != kNone) {
            eff.writes.push_back({c, shape_ok ? ld : 0});
            add_comp_read(c);
          }
          mode_ok = shape_ok;
        }
        break;
      }
      case AdjMode::Lp: {
        if (op.n_in >= 1) {
          const ValueId dst = m.in(op, 0);
          const uint32_t c = cell_of(dst);
          const int64_t ld = val_len(dst);
          if (c != kNone) {
            eff.writes.push_back({c, ld > 0 ? ld : 0});
            add_comp_read(c);
          }
          mode_ok = ld > 0;
        }
        break;
      }
      case AdjMode::UnaryRule: {
        if (op.n_in >= 4) {
          const ValueId dst = m.in(op, 0);
          const ValueId seed = m.in(op, 3);
          const uint32_t c = cell_of(dst);
          const int64_t ld = val_len(dst);
          const int64_t ls = val_len(seed);
          // UnaryRule writes exactly L(seed) elements.
          const bool shape_ok = ld > 0 && ls == ld;
          if (c != kNone) {
            eff.writes.push_back({c, ls > 0 ? ls : 0});
            add_comp_read(c);
          }
          mode_ok = adj_accum_supports_overwrite(op) && shape_ok;
        }
        break;
      }
      case AdjMode::BinaryRule: {
        if (op.n_in >= 6) {
          const int64_t n = val_len(m.in(op, 5));
          const bool act_a = ((op.aux >> 16) & 1u) != 0;
          const bool act_b = ((op.aux >> 17) & 1u) != 0;
          bool shape_ok = n > 0;
          if (act_a) {
            const uint32_t c = cell_of(m.in(op, 0));
            const bool a_ok =
                val_len(m.in(op, 0)) == n && val_len(m.in(op, 2)) == n;
            shape_ok = shape_ok && a_ok;
            if (c != kNone) {
              eff.writes.push_back({c, a_ok ? n : 0});
              add_comp_read(c);
            }
          }
          if (act_b) {
            const uint32_t c = cell_of(m.in(op, 1));
            const bool b_ok =
                val_len(m.in(op, 1)) == n && val_len(m.in(op, 3)) == n;
            shape_ok = shape_ok && b_ok;
            if (c != kNone) {
              eff.writes.push_back({c, b_ok ? n : 0});
              add_comp_read(c);
            }
          }
          mode_ok = adj_accum_supports_overwrite(op) && shape_ok;
        }
        break;
      }
      case AdjMode::TernaryRule: {
        if (op.n_in >= 8) {
          const int64_t n = val_len(m.in(op, 7));
          bool shape_ok = n > 0;
          for (int k = 0; k < 3; ++k) {
            if (((op.aux >> (16 + k)) & 1u) == 0) continue;
            const uint32_t c = cell_of(m.in(op, k));
            const bool k_ok =
                val_len(m.in(op, k)) == n && val_len(m.in(op, 3 + k)) == n;
            shape_ok = shape_ok && k_ok;
            if (c != kNone) {
              eff.writes.push_back({c, k_ok ? n : 0});
              add_comp_read(c);
            }
          }
          mode_ok = adj_accum_supports_overwrite(op) && shape_ok;
        }
        break;
      }
      case AdjMode::Index:
      case AdjMode::Scatter:
      case AdjMode::GatherFrom:
      case AdjMode::InsertPull:
      case AdjMode::SelectRoute:
      case AdjMode::ReduceRule:
      case AdjMode::DotRule:
      case AdjMode::Count_: {
        for (int k = 0; k < op.n_in; ++k) {
          if (!adj_writes(op, k)) continue;
          const uint32_t c = cell_of(m.in(op, k));
          if (c != kNone) {
            eff.writes.push_back({c, val_len(m.in(op, k))});
            add_comp_read(c);
          }
        }
        mode_ok = false;
        break;
      }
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
    // OP_DOT variant 1 (dot_self) writes 2*out_adj*in[0] to in_adj[0] only.
    const int limit =
        (!is_dens && site.opcode == OP_DOT && site.variant == 1) ? 1 : n;
    const int64_t out_len = k_out >= 1 ? val_len(m.in(op, 2 * n + k_out)) : -1;
    bool shape_ok =
        site.dyn_lengths == 0 &&
        (is_dens || kernel_supports_adj_overwrite(site.opcode, site.variant));

    for (int k = 0; k < limit && k < op.n_in; ++k) {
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
        switch (site.opcode) {
          case OP_NEG:
          case OP_EXPV:
          case OP_LOGV:
          case OP_INV_LOGIT:
          case OP_SQRT:
          case OP_SQUARE:
          case OP_POW_INT:
            wlen = out_len;
            k_ok = k_ok && k_out >= 1 && out_len == orig_len;
            break;
          case OP_ADD:
          case OP_SUB:
          case OP_MUL:
            wlen = (primal_len == 1) ? 1 : out_len;
            k_ok = k_ok && k_out >= 1 &&
                   (primal_len == 1 || primal_len == out_len);
            break;
          case OP_DOT:
            k_ok =
                k_ok &&
                (site.variant == 1 ||
                 (n >= 2 && val_len(m.in(op, n)) == val_len(m.in(op, n + 1))));
            break;
          case OP_CATEGORICAL_LOGIT_GLM_LPMF:
            k_ok = k_ok && k < 3;
            break;
          default:
            k_ok = false;
            break;
        }
      }
      shape_ok = shape_ok && k_ok;
      eff.writes.push_back({c, k_ok ? wlen : 0});
      add_comp_read(c);
    }
    eff.can_overwrite =
        shape_ok && (op.flags & kCompensated) == 0 && distinct_full_writes();
    return eff;
  }

  return eff;
}

}  // namespace ir
}  // namespace stanli
