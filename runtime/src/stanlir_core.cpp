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

void lower_to_core(Module& m) {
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

}  // namespace ir
}  // namespace stanli
