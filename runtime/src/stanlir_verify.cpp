// MLIR-style inter-pass IR verifier for StanLIR modules.
#include <stanli/stanlir_verify.hpp>

#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_block_plan.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stanli {
namespace ir {

namespace {

StageMask stage_mask_of(IrStage stage) {
  switch (stage) {
    case IrStage::High:
      return kStageHigh;
    case IrStage::PostAD:
      return kStagePostAD;
    case IrStage::Core:
      return kStageCore;
  }
  return kStageHigh;
}

bool env_truthy(const char* v) {
  if (!v || !*v) return false;
  if (std::strcmp(v, "1") == 0) return true;
  std::string s;
  for (const unsigned char* p = reinterpret_cast<const unsigned char*>(v); *p;
       ++p)
    s.push_back(static_cast<char>(std::tolower(*p)));
  return s == "true" || s == "yes" || s == "on";
}

bool env_falsy(const char* v) {
  if (!v || !*v) return false;
  if (std::strcmp(v, "0") == 0) return true;
  std::string s;
  for (const unsigned char* p = reinterpret_cast<const unsigned char*>(v); *p;
       ++p)
    s.push_back(static_cast<char>(std::tolower(*p)));
  return s == "false" || s == "no" || s == "off";
}

bool types_compatible(const Type& a, const Type& b) {
  return a.elem == b.elem && a.size() == b.size();
}

bool op_allows_compensated(OpKind kind) {
  return kind == OpKind::TargetAdd || kind == OpKind::AdjAccum ||
         kind == OpKind::CallKernel;
}

bool broadcast_len_ok(int64_t in_len, int64_t out_len) {
  if (in_len < 0 || out_len < 0) return false;
  if (out_len == 1) return in_len == 1;
  return in_len == out_len || in_len == 1;
}

bool adj_offsets_overlap(int64_t a0, int64_t alen, int64_t b0, int64_t blen) {
  return a0 < b0 + blen && b0 < a0 + alen;
}

struct Verifier {
  const Module& m;
  IrStage stage;
  VerifyError* err;
  const char* context;
  std::vector<uint8_t> non_bwd_defs;
  bool non_bwd_defs_built = false;
  std::vector<int64_t> cur_cell_len;

  bool fail(std::string msg, FuncId fn = {}, RegionId reg = {}, OpId op = {}) {
    if (err) {
      if (context && *context) {
        err->message = std::string(context) + ": " + std::move(msg);
      } else {
        err->message = std::move(msg);
      }
      err->func = fn;
      err->region = reg;
      err->op = op;
    }
    return false;
  }

  bool check_type(ValueId v, FuncId fn, RegionId reg, OpId op) {
    if (!v.valid() || v.v >= m.types.size())
      return fail("ValueId " + std::to_string(v.v) + " out of range (types=" +
                      std::to_string(m.types.size()) + ")",
                  fn, reg, op);
    const Type& t = m.types[v.v];
    if (t.rank > 4)
      return fail("ValueId " + std::to_string(v.v) + " has invalid rank " +
                      std::to_string(t.rank),
                  fn, reg, op);
    for (int k = 0; k < t.rank; ++k) {
      if (t.dims[static_cast<size_t>(k)] < 0)
        return fail("ValueId " + std::to_string(v.v) + " has negative dim " +
                        std::to_string(t.dims[static_cast<size_t>(k)]),
                    fn, reg, op);
    }
    return true;
  }

  // Collects all ValueIds defined by non-Bwd functions in `m` so Bwd
  // verification can distinguish valid Fwd/plain primal references from
  // undefined ValueIds.
  void build_non_bwd_defs() {
    if (non_bwd_defs_built) return;
    non_bwd_defs_built = true;
    non_bwd_defs.assign(m.types.size(), 0);
    std::vector<uint8_t> seen_reg(m.regions.size(), 0);
    std::vector<RegionId> stack;
    for (const Function& f : m.functions) {
      if (f.role == FunctionRole::Bwd) continue;
      for (ValueId p : f.params)
        if (p.valid() && p.v < non_bwd_defs.size()) non_bwd_defs[p.v] = 1;
      if (f.body.valid() && f.body.v < m.regions.size())
        stack.push_back(f.body);
      while (!stack.empty()) {
        const RegionId r = stack.back();
        stack.pop_back();
        if (seen_reg[r.v]) continue;
        seen_reg[r.v] = 1;
        const Region& reg = m.regions[r.v];
        for (ValueId a : reg.args)
          if (a.valid() && a.v < non_bwd_defs.size()) non_bwd_defs[a.v] = 1;
        for (OpId oi : reg.ops) {
          if (!oi.valid() || oi.v >= m.num_ops()) continue;
          const Op op = m.op(oi);
          if (static_cast<size_t>(op.first_out) + op.n_out <=
              m.operands.size()) {
            for (int k = 0; k < op.n_out; ++k) {
              const ValueId y = m.out(op, k);
              if (y.valid() && y.v < non_bwd_defs.size()) non_bwd_defs[y.v] = 1;
            }
          }
          if (op.n_regions > 0 &&
              static_cast<size_t>(op.first_region) + op.n_regions <=
                  m.regions.size()) {
            for (int k = 0; k < op.n_regions; ++k)
              stack.push_back(op.region_id(k));
          }
        }
      }
    }
  }

  bool has_adj_cell(const Function& f, ValueId v) const {
    return v.valid() && v.v < f.val_to_adj_cell.size() &&
           f.val_to_adj_cell[v.v] != kNone &&
           f.val_to_adj_cell[v.v] < f.n_adj_cells;
  }

  bool has_comp_cell(const Function& f, ValueId v) const {
    if (!has_adj_cell(f, v)) return false;
    const uint32_t cell = f.val_to_adj_cell[v.v];
    return cell < f.comp_cell.size() && f.comp_cell[cell] != kNone &&
           f.comp_cell[cell] < f.n_adj_cells;
  }

  // Validates operand/result element types and lengths for each op kind (F01).
  bool verify_op_types(FuncId fn_id, RegionId r, OpId oi, const Op& op) {
    auto len_of = [&](ValueId v) -> int64_t { return m.types[v.v].size(); };
    switch (op.kind) {
      case OpKind::Arg: {
        if (!m.data_pool.empty()) {
          const int64_t sz = len_of(m.out(op, 0));
          if (sz < 0 || static_cast<size_t>(op.aux) > m.data_pool.size() ||
              static_cast<size_t>(sz) > m.data_pool.size() - op.aux) {
            return fail("Arg data_pool range [" + std::to_string(op.aux) +
                            ", +" + std::to_string(sz) +
                            ") out of bounds (data_pool=" +
                            std::to_string(m.data_pool.size()) + ")",
                        fn_id, r, oi);
          }
        }
        return true;
      }
      case OpKind::Unary: {
        const int64_t lx = len_of(m.in(op, 0));
        const int64_t ly = len_of(m.out(op, 0));
        if (lx != ly) {
          return fail("Unary input length (" + std::to_string(lx) +
                          ") != output length (" + std::to_string(ly) + ")",
                      fn_id, r, oi);
        }
        return true;
      }
      case OpKind::Binary:
      case OpKind::Cmp: {
        const int64_t ly = len_of(m.out(op, 0));
        for (int k = 0; k < 2; ++k) {
          const int64_t lk = len_of(m.in(op, k));
          if (!broadcast_len_ok(lk, ly)) {
            return fail(std::string(op_kind_name(op.kind)) + " operand " +
                            std::to_string(k) + " length (" +
                            std::to_string(lk) +
                            ") incompatible with output length (" +
                            std::to_string(ly) + ")",
                        fn_id, r, oi);
          }
        }
        return true;
      }
      case OpKind::Ternary:
      case OpKind::Select: {
        const int64_t ly = len_of(m.out(op, 0));
        for (int k = 0; k < 3; ++k) {
          const int64_t lk = len_of(m.in(op, k));
          if (!broadcast_len_ok(lk, ly)) {
            return fail(std::string(op_kind_name(op.kind)) + " operand " +
                            std::to_string(k) + " length (" +
                            std::to_string(lk) +
                            ") incompatible with output length (" +
                            std::to_string(ly) + ")",
                        fn_id, r, oi);
          }
        }
        return true;
      }
      case OpKind::Cast: {
        const Type& xt = m.types[m.in(op, 0).v];
        const Type& yt = m.types[m.out(op, 0).v];
        if (xt.size() != yt.size()) {
          return fail("Cast input length (" + std::to_string(xt.size()) +
                          ") != output length (" + std::to_string(yt.size()) +
                          ")",
                      fn_id, r, oi);
        }
        const CastOp cop = static_cast<CastOp>(op.sub);
        if ((cop == CastOp::ToF64 && yt.elem != Elem::F64) ||
            (cop == CastOp::ToI32 && yt.elem != Elem::I32) ||
            (cop == CastOp::ToI1 && yt.elem != Elem::I1)) {
          return fail(std::string("Cast output elem does not match ") +
                          cast_op_name(cop),
                      fn_id, r, oi);
        }
        return true;
      }
      case OpKind::Reduce: {
        if (len_of(m.out(op, 0)) != 1) {
          return fail("Reduce output must be scalar", fn_id, r, oi);
        }
        return true;
      }
      case OpKind::Extract: {
        const Type& xt = m.types[m.in(op, 0).v];
        if (len_of(m.out(op, 0)) != 1) {
          return fail("Extract output must be scalar", fn_id, r, oi);
        }
        for (int k = 1; k < op.n_in; ++k) {
          if (len_of(m.in(op, k)) != 1) {
            return fail("Extract index operand " + std::to_string(k) +
                            " must be scalar",
                        fn_id, r, oi);
          }
        }
        const int n_idx = op.n_in - 1;
        if (n_idx != 1 && n_idx != xt.rank) {
          return fail("Extract index count (" + std::to_string(n_idx) +
                          ") does not match rank (" + std::to_string(xt.rank) +
                          ")",
                      fn_id, r, oi);
        }
        return true;
      }
      case OpKind::ScatterAdd: {
        const int64_t lb = len_of(m.in(op, 0));
        const int64_t lidx = len_of(m.in(op, 1));
        const int64_t lv = len_of(m.in(op, 2));
        const int64_t ly = len_of(m.out(op, 0));
        if (lb != ly) {
          return fail("ScatterAdd base length (" + std::to_string(lb) +
                          ") != output length (" + std::to_string(ly) + ")",
                      fn_id, r, oi);
        }
        if (lv != lidx && lv != 1) {
          return fail("ScatterAdd value length (" + std::to_string(lv) +
                          ") incompatible with index length (" +
                          std::to_string(lidx) + ")",
                      fn_id, r, oi);
        }
        return true;
      }
      case OpKind::Broadcast: {
        if (len_of(m.in(op, 0)) != 1) {
          return fail("Broadcast input must be scalar", fn_id, r, oi);
        }
        return true;
      }
      case OpKind::Reshape:
      case OpKind::Copy: {
        const int64_t lx = len_of(m.in(op, 0));
        const int64_t ly = len_of(m.out(op, 0));
        if (lx != ly) {
          return fail(std::string(op_kind_name(op.kind)) + " input length (" +
                          std::to_string(lx) + ") != output length (" +
                          std::to_string(ly) + ")",
                      fn_id, r, oi);
        }
        return true;
      }
      case OpKind::Concat: {
        const int64_t ly = len_of(m.out(op, 0));
        int64_t sum = 0;
        for (int k = 0; k < op.n_in; ++k) {
          const int64_t lk = len_of(m.in(op, k));
          if (lk < 0 || lk > std::numeric_limits<int64_t>::max() - sum) {
            return fail("Concat input length overflow", fn_id, r, oi);
          }
          sum += lk;
        }
        if (sum != ly) {
          return fail("Concat input length sum (" + std::to_string(sum) +
                          ") != output length (" + std::to_string(ly) + ")",
                      fn_id, r, oi);
        }
        return true;
      }
      case OpKind::DotRun: {
        const int64_t la = len_of(m.in(op, 0));
        const int64_t lsa = len_of(m.in(op, 1));
        const int64_t lb = len_of(m.in(op, 2));
        const int64_t lsb = len_of(m.in(op, 3));
        const int64_t ly = len_of(m.out(op, 0));
        const int64_t n = static_cast<int64_t>(op.aux);
        if (lsa != 1 || lsb != 1 || ly != 1) {
          return fail("DotRun start indices and output must be scalar", fn_id,
                      r, oi);
        }
        if (n < 0 || n > la || n > lb) {
          return fail("DotRun length (" + std::to_string(n) +
                          ") exceeds operand length",
                      fn_id, r, oi);
        }
        return true;
      }
      case OpKind::Const:
      case OpKind::Insert:
      case OpKind::Gather:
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
      case OpKind::CheckIndex:
      case OpKind::CustomVjp:
      case OpKind::Count_:
        return true;
    }
    return true;
  }

  // Validates CallKernel against its KernelSite and guards adjoint_mask shifts
  // against shift UB for input indices >= 8 (F14).
  bool verify_call_kernel_site(FuncId fn_id, const Function& f, RegionId r,
                               OpId oi, const Op& op, bool compensated,
                               bool adj_overwrite) {
    if (op.aux >= m.sites.size()) {
      return fail(
          "CallKernel SiteId " + std::to_string(op.aux) +
              " out of bounds (sites=" + std::to_string(m.sites.size()) + ")",
          fn_id, r, oi);
    }
    if (op.sub >= kKernelCallCount) {
      return fail("invalid KernelCall sub " + std::to_string(op.sub), fn_id, r,
                  oi);
    }
    const KernelSite& site = m.sites[op.aux];
    if (site.noexcept_call && !calls_directly(site)) {
      return fail("CallKernel site " + std::to_string(op.aux) +
                      " is noexcept_call but may throw or needs a "
                      "context field that a direct call leaves unset",
                  fn_id, r, oi);
    }
    const KernelCall call = static_cast<KernelCall>(op.sub);
    if (stage == IrStage::High && call != KernelCall::Forward) {
      return fail("non-Forward CallKernel is illegal in stage High", fn_id, r,
                  oi);
    }
    if (f.multi_sweep && (call == KernelCall::BackwardPop ||
                          call == KernelCall::DensityBackwardPop)) {
      return fail("multi_sweep function cannot use popping CallKernel", fn_id,
                  r, oi);
    }
    const bool is_bwd = is_backward_kernel_call(op.sub);
    if (!is_bwd) {
      if (site.n_in != 0 && op.n_in != site.n_in) {
        return fail("CallKernel n_in (" + std::to_string(op.n_in) +
                        ") != site.n_in (" + std::to_string(site.n_in) + ")",
                    fn_id, r, oi);
      }
      if (site.make_state != nullptr) {
        for (int k = 0; k < op.n_in && k < 6; ++k) {
          if (site.in_len[static_cast<size_t>(k)] > 0 &&
              m.types[m.in(op, k).v].size() !=
                  site.in_len[static_cast<size_t>(k)]) {
            return fail("CallKernel stateful input " + std::to_string(k) +
                            " length != site.in_len",
                        fn_id, r, oi);
          }
        }
        if (op.n_out >= 1 && site.out_len > 0 &&
            m.types[m.out(op, 0).v].size() != site.out_len) {
          return fail("CallKernel stateful output 0 length != site.out_len",
                      fn_id, r, oi);
        }
      }
    } else {
      const int n_fwd_in = static_cast<int>(op.law);
      if (n_fwd_in > 8) {
        return fail("backward CallKernel forward input count (" +
                        std::to_string(n_fwd_in) +
                        ") exceeds adjoint_mask width (8)",
                    fn_id, r, oi);
      }
      if (2 * n_fwd_in > static_cast<int>(op.n_in) ||
          (static_cast<int>(op.n_in) - 2 * n_fwd_in) % 2 != 0) {
        return fail("backward CallKernel operand count invalid", fn_id, r, oi);
      }
      if (site.n_in != 0 && n_fwd_in != site.n_in) {
        return fail("backward CallKernel n_fwd_in (" +
                        std::to_string(n_fwd_in) + ") != site.n_in (" +
                        std::to_string(site.n_in) + ")",
                    fn_id, r, oi);
      }
      const int n_fwd_out = (static_cast<int>(op.n_in) - 2 * n_fwd_in) / 2;
      if (site.make_state != nullptr) {
        for (int k = 0; k < n_fwd_in && k < 6; ++k) {
          if (site.in_len[static_cast<size_t>(k)] > 0 &&
              m.types[m.in(op, n_fwd_in + k).v].size() !=
                  site.in_len[static_cast<size_t>(k)]) {
            return fail("backward CallKernel stateful primal input " +
                            std::to_string(k) + " length != site.in_len",
                        fn_id, r, oi);
          }
        }
        if (n_fwd_out >= 1 && site.out_len > 0 &&
            m.types[m.in(op, 2 * n_fwd_in + n_fwd_out).v].size() !=
                site.out_len) {
          return fail("backward CallKernel stateful output 0 != site.out_len",
                      fn_id, r, oi);
        }
      }
      const uint8_t amask = site.adjoint_mask;
      for (int k = 0; k < n_fwd_in; ++k) {
        if (((amask >> k) & 1u) == 0) continue;
        const ValueId in_v = m.in(op, k);
        if (!has_adj_cell(f, in_v)) continue;
        const uint32_t in_c = f.val_to_adj_cell[in_v.v];
        for (int j = 0; j < n_fwd_out; ++j) {
          const ValueId out_v = m.in(op, 2 * n_fwd_in + j);
          if (has_adj_cell(f, out_v) && f.val_to_adj_cell[out_v.v] == in_c) {
            return fail(
                "backward CallKernel writable input aliases output adjoint "
                "cell",
                fn_id, r, oi);
          }
        }
      }
    }
    if (compensated) {
      if (!is_bwd) {
        return fail("only backward CallKernel may carry kCompensated", fn_id, r,
                    oi);
      }
      const int n_fwd_in = static_cast<int>(op.law);
      const uint8_t amask = site.adjoint_mask;
      bool any_comp = false;
      for (int k = 0; k < n_fwd_in && k < 8; ++k) {
        if (((amask >> k) & 1u) != 0 && has_comp_cell(f, m.in(op, k)))
          any_comp = true;
      }
      if (!any_comp) {
        return fail(
            "kCompensated backward CallKernel has no target with valid "
            "comp_cell",
            fn_id, r, oi);
      }
    }
    if (adj_overwrite) {
      const bool is_dens =
          op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardPop) ||
          op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardRead);
      if (!is_dens && site.adj_overwrite == nullptr) {
        return fail("CallKernel opcode does not support kAdjOverwrite", fn_id,
                    r, oi);
      }
      const AdjOpEffects eff = decode_adj_op_effects(m, f, cur_cell_len, op);
      if (eff.writes.empty()) {
        return fail("kAdjOverwrite CallKernel writes no adjoint cell", fn_id, r,
                    oi);
      }
      if (!eff.can_overwrite) {
        return fail(
            "kAdjOverwrite CallKernel lacks distinct full-cell write coverage",
            fn_id, r, oi);
      }
    }
    return true;
  }

  // Validates AdjAccum mode-specific operand counts and bounds (F15).
  bool verify_adj_mode(FuncId fn_id, const Function&, RegionId r, OpId oi,
                       const Op& op) {
    if (op.sub >= static_cast<uint16_t>(AdjMode::Count_)) {
      return fail("invalid AdjMode sub " + std::to_string(op.sub), fn_id, r,
                  oi);
    }
    const AdjMode mode = static_cast<AdjMode>(op.sub);
    if (stage == IrStage::Core && mode == AdjMode::ReduceRule) {
      return fail("AdjMode::ReduceRule is illegal in stage Core", fn_id, r, oi);
    }
    auto len_of = [&](int k) -> int64_t {
      return m.types[m.in(op, k).v].size();
    };
    auto bad_arity = [&](const char* expected) {
      return fail(std::string("AdjAccum::") + adj_mode_name(mode) + " n_in=" +
                      std::to_string(op.n_in) + ", expected " + expected,
                  fn_id, r, oi);
    };
    switch (mode) {
      case AdjMode::Whole:
        if (op.n_in != 2) return bad_arity("2");
        if (len_of(0) < 0 || len_of(1) < 0 ||
            !(len_of(0) == len_of(1) || len_of(0) == 1 || len_of(1) == 1)) {
          return fail("AdjAccum::Whole operand lengths incompatible", fn_id, r,
                      oi);
        }
        break;
      case AdjMode::Assign:
        if (op.n_in != 2) return bad_arity("2");
        if (len_of(0) <= 0 || len_of(0) != len_of(1)) {
          return fail("AdjAccum::Assign operand lengths mismatch", fn_id, r,
                      oi);
        }
        break;
      case AdjMode::Index: {
        if (op.n_in < 3 || op.n_in > 6) return bad_arity("[3, 6]");
        if (len_of(1) != 1) {
          return fail("AdjAccum::Index source must be scalar", fn_id, r, oi);
        }
        for (int k = 2; k < op.n_in; ++k) {
          if (len_of(k) != 1) {
            return fail("AdjAccum::Index index operand must be scalar", fn_id,
                        r, oi);
          }
        }
        const int n_idx = op.n_in - 2;
        const int dst_rank = m.types[m.in(op, 0).v].rank;
        if (n_idx != 1 && n_idx != dst_rank) {
          return fail("AdjAccum::Index index count does not match dst rank",
                      fn_id, r, oi);
        }
        break;
      }
      case AdjMode::Slice: {
        if (op.n_in != 2) return bad_arity("2");
        const int64_t ld = len_of(0), ls = len_of(1);
        if (ld < 0 || static_cast<int64_t>(op.aux) > ls ||
            ld > ls - static_cast<int64_t>(op.aux)) {
          return fail("AdjAccum::Slice range out of source bounds", fn_id, r,
                      oi);
        }
        break;
      }
      case AdjMode::Scatter: {
        if (op.n_in != 3) return bad_arity("3");
        const int64_t ld = len_of(0), ls = len_of(1), lidx = len_of(2);
        if (op.law & kGatherRun) {
          if (lidx != 1 || ls > ld) {
            return fail("AdjAccum::Scatter kGatherRun shape invalid", fn_id, r,
                        oi);
          }
        } else if (ls != lidx && ls != 1) {
          return fail("AdjAccum::Scatter source length incompatible with index",
                      fn_id, r, oi);
        }
        break;
      }
      case AdjMode::GatherFrom: {
        if (op.n_in != 3) return bad_arity("3");
        const int64_t ld = len_of(0), lidx = len_of(2);
        if (ld != lidx && ld != 1) {
          return fail("AdjAccum::GatherFrom dst length incompatible with index",
                      fn_id, r, oi);
        }
        break;
      }
      case AdjMode::InsertPull: {
        if (op.n_in < 3 || op.n_in > 6) return bad_arity("[3, 6]");
        const int64_t lv = len_of(0), lxp = len_of(1);
        if (op.law & kInsertRun) {
          if (op.n_in != 3 || len_of(2) != 1 || lv < 1 || lv > lxp) {
            return fail("AdjAccum::InsertPull kInsertRun shape invalid", fn_id,
                        r, oi);
          }
        } else if (op.n_in == 3 && m.types[m.in(op, 2).v].rank >= 1) {
          const int64_t lidx = len_of(2);
          if (lv != lidx && lv != 1) {
            return fail("AdjAccum::InsertPull multi-index shape invalid", fn_id,
                        r, oi);
          }
        } else {
          if (lv != 1) {
            return fail("AdjAccum::InsertPull scalar dst must have length 1",
                        fn_id, r, oi);
          }
          for (int k = 2; k < op.n_in; ++k) {
            if (len_of(k) != 1) {
              return fail("AdjAccum::InsertPull index operand must be scalar",
                          fn_id, r, oi);
            }
          }
        }
        break;
      }
      case AdjMode::Lp:
        if (op.n_in != 1) return bad_arity("1");
        if (len_of(0) <= 0) {
          return fail("AdjAccum::Lp dst length must be positive", fn_id, r, oi);
        }
        break;
      case AdjMode::SelectRoute: {
        if (op.n_in != 3) return bad_arity("3");
        const int64_t n = len_of(2);
        if (!broadcast_len_ok(len_of(1), n) ||
            !broadcast_len_ok(len_of(0), n)) {
          return fail("AdjAccum::SelectRoute operand lengths incompatible",
                      fn_id, r, oi);
        }
        break;
      }
      case AdjMode::UnaryRule: {
        if (op.n_in != 4) return bad_arity("4");
        if ((op.aux & 0xFFFFu) >= static_cast<uint32_t>(UnaryOp::Count_)) {
          return fail("AdjAccum::UnaryRule invalid UnaryOp", fn_id, r, oi);
        }
        const int64_t n = len_of(3);
        if (len_of(0) < n || len_of(1) < n || len_of(2) < n) {
          return fail("AdjAccum::UnaryRule operand lengths incompatible", fn_id,
                      r, oi);
        }
        break;
      }
      case AdjMode::BinaryRule: {
        if (op.n_in != 6) return bad_arity("6");
        if ((op.aux & 0xFFFFu) >= static_cast<uint32_t>(BinaryOp::Count_)) {
          return fail("AdjAccum::BinaryRule invalid BinaryOp", fn_id, r, oi);
        }
        const int64_t n = len_of(5);
        if (!broadcast_len_ok(len_of(2), n) ||
            !broadcast_len_ok(len_of(3), n) || len_of(4) != n) {
          return fail("AdjAccum::BinaryRule primal lengths incompatible", fn_id,
                      r, oi);
        }
        break;
      }
      case AdjMode::TernaryRule: {
        if (op.n_in != 8) return bad_arity("8");
        if ((op.aux & 0xFFFFu) >= static_cast<uint32_t>(TernaryOp::Count_)) {
          return fail("AdjAccum::TernaryRule invalid TernaryOp", fn_id, r, oi);
        }
        const int64_t n = len_of(7);
        for (int k = 0; k < 3; ++k) {
          if (!broadcast_len_ok(len_of(3 + k), n)) {
            return fail("AdjAccum::TernaryRule primal length incompatible",
                        fn_id, r, oi);
          }
        }
        break;
      }
      case AdjMode::ReduceRule: {
        if (op.n_in != 4) return bad_arity("4");
        if (op.aux >= static_cast<uint32_t>(ReduceOp::Count_)) {
          return fail("AdjAccum::ReduceRule invalid ReduceOp", fn_id, r, oi);
        }
        if (len_of(0) != len_of(1) || len_of(2) != 1 || len_of(3) != 1) {
          return fail("AdjAccum::ReduceRule operand lengths incompatible",
                      fn_id, r, oi);
        }
        break;
      }
      case AdjMode::DotRule: {
        if (op.n_in != 7) return bad_arity("7");
        const int64_t n = static_cast<int64_t>(op.aux);
        if (len_of(3) != 1 || len_of(5) != 1 || len_of(6) != 1) {
          return fail("AdjAccum::DotRule start indices and seed must be scalar",
                      fn_id, r, oi);
        }
        if (n < 0 || n > len_of(2) || n > len_of(4)) {
          return fail("AdjAccum::DotRule length exceeds operand length", fn_id,
                      r, oi);
        }
        break;
      }
      case AdjMode::Count_:
        return fail("invalid AdjMode::Count_", fn_id, r, oi);
    }
    return true;
  }

  // First pass for a Bwd function: collect every ValueId defined inside Bwd
  // while checking region bounds and single-definition within Bwd.
  bool collect_bwd_defs(FuncId fn_id, RegionId r,
                        std::vector<uint8_t>& visited_reg,
                        std::vector<uint8_t>& bwd_defs) {
    if (!r.valid() || r.v >= m.regions.size())
      return fail("RegionId " + std::to_string(r.v) + " out of range", fn_id,
                  r);
    if (visited_reg[r.v])
      return fail("region " + std::to_string(r.v) +
                      " visited more than once in function",
                  fn_id, r);
    visited_reg[r.v] = 1;
    const Region& reg = m.regions[r.v];
    for (ValueId a : reg.args) {
      if (!check_type(a, fn_id, r, {})) return false;
      if (bwd_defs[a.v])
        return fail("SSA violation: ValueId " + std::to_string(a.v) +
                        " defined more than once",
                    fn_id, r);
      bwd_defs[a.v] = 1;
    }
    for (OpId oi : reg.ops) {
      if (!oi.valid() || oi.v >= m.num_ops())
        return fail("OpId " + std::to_string(oi.v) + " out of range (ops=" +
                        std::to_string(m.num_ops()) + ")",
                    fn_id, r, oi);
      const Op op = m.op(oi);
      if (static_cast<size_t>(op.first_out) + op.n_out > m.operands.size())
        return fail("op output slice out of operands bounds", fn_id, r, oi);
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId y = m.out(op, k);
        if (!check_type(y, fn_id, r, oi)) return false;
        if (bwd_defs[y.v])
          return fail("SSA violation: ValueId " + std::to_string(y.v) +
                          " defined more than once",
                      fn_id, r, oi);
        bwd_defs[y.v] = 1;
      }
      if (op.n_regions > 0) {
        if (static_cast<size_t>(op.first_region) + op.n_regions >
            m.regions.size())
          return fail("op region slice out of regions bounds", fn_id, r, oi);
        for (int k = 0; k < op.n_regions; ++k) {
          if (!collect_bwd_defs(fn_id, op.region_id(k), visited_reg, bwd_defs))
            return false;
        }
      }
    }
    return true;
  }

  bool verify_yield_types(FuncId fn_id, RegionId reg, OpId op_id,
                          const char* what, ValueId a, ValueId b) {
    if (!types_compatible(m.types[a.v], m.types[b.v]))
      return fail(std::string(what) + " type mismatch (ValueId " +
                      std::to_string(a.v) + " vs " + std::to_string(b.v) + ")",
                  fn_id, reg, op_id);
    return true;
  }

  bool verify_region(FuncId fn_id, const Function& f, RegionId r, bool is_body,
                     int loop_depth, std::vector<uint8_t>& visited_reg,
                     std::vector<uint8_t>& defined,
                     std::vector<uint8_t>& in_scope,
                     std::vector<uint8_t>& branch_in_scope,
                     std::vector<ValueId>* commit_branch_defs,
                     const std::vector<uint8_t>* bwd_defs) {
    if (!r.valid() || r.v >= m.regions.size())
      return fail("RegionId " + std::to_string(r.v) + " out of range", fn_id,
                  r);
    if (visited_reg[r.v])
      return fail("region " + std::to_string(r.v) +
                      " visited more than once in function",
                  fn_id, r);
    visited_reg[r.v] = 1;

    const bool is_bwd = (f.role == FunctionRole::Bwd);
    const bool is_fwdbwd = (f.role == FunctionRole::FwdBwd);
    const Region& reg = m.regions[r.v];
    struct ScopeGuard {
      std::vector<uint8_t>& in_scope;
      std::vector<uint8_t>& branch_in_scope;
      std::vector<ValueId> scope_vals;
      std::vector<ValueId> local_branch_vals;
      ~ScopeGuard() {
        for (ValueId v : scope_vals) in_scope[v.v] = 0;
        for (ValueId v : local_branch_vals) branch_in_scope[v.v] = 0;
      }
    } scope{in_scope, branch_in_scope, {}, {}};
    std::vector<ValueId>& scope_vals = scope.scope_vals;
    std::vector<ValueId>& local_branch_vals = scope.local_branch_vals;
    scope_vals.reserve(reg.args.size() + reg.ops.size());
    auto record_branch_def = [&](ValueId v) {
      if (commit_branch_defs) {
        commit_branch_defs->push_back(v);
      } else if (!branch_in_scope[v.v]) {
        branch_in_scope[v.v] = 1;
        local_branch_vals.push_back(v);
      }
    };

    for (ValueId a : reg.args) {
      if (!check_type(a, fn_id, r, {})) {
        return false;
      }
      if (!is_bwd && defined[a.v]) {
        return fail("SSA violation: region arg ValueId " + std::to_string(a.v) +
                        " defined more than once",
                    fn_id, r);
      }
      defined[a.v] = 1;
      in_scope[a.v] = 1;
      scope_vals.push_back(a);
    }

    const StageMask sm = stage_mask_of(stage);
    for (size_t pos = 0; pos < reg.ops.size(); ++pos) {
      const OpId oi = reg.ops[pos];
      if (!oi.valid() || oi.v >= m.num_ops()) {
        return fail("OpId " + std::to_string(oi.v) + " out of range (ops=" +
                        std::to_string(m.num_ops()) + ")",
                    fn_id, r, oi);
      }
      const Op op = m.op(oi);
      if (static_cast<size_t>(op.kind) >= kOpKindCount) {
        return fail(
            "invalid OpKind " + std::to_string(static_cast<uint16_t>(op.kind)),
            fn_id, r, oi);
      }
      if (static_cast<size_t>(op.first_in) + op.n_in > m.operands.size()) {
        return fail("op input slice out of operands bounds", fn_id, r, oi);
      }
      if (static_cast<size_t>(op.first_out) + op.n_out > m.operands.size()) {
        return fail("op output slice out of operands bounds", fn_id, r, oi);
      }
      if (op.n_regions > 0 &&
          static_cast<size_t>(op.first_region) + op.n_regions >
              m.regions.size()) {
        return fail("op region slice out of regions bounds", fn_id, r, oi);
      }

      // Op table stage & arity conformance.
      if (!op_legal_in(op.kind, sm)) {
        return fail(std::string("op ") + op_kind_name(op.kind) +
                        " is illegal in stage " + ir_stage_name(stage),
                    fn_id, r, oi);
      }
      const OpTraits& tr = op_traits(op.kind);
      if (static_cast<int>(op.n_in) < tr.min_in ||
          (tr.max_in >= 0 && static_cast<int>(op.n_in) > tr.max_in)) {
        return fail(std::string("op ") + op_kind_name(op.kind) +
                        " has n_in=" + std::to_string(op.n_in) + " outside [" +
                        std::to_string(tr.min_in) + ", " +
                        std::to_string(tr.max_in) + "]",
                    fn_id, r, oi);
      }
      if (static_cast<int>(op.n_out) < tr.min_out ||
          (tr.max_out >= 0 && static_cast<int>(op.n_out) > tr.max_out)) {
        return fail(std::string("op ") + op_kind_name(op.kind) +
                        " has n_out=" + std::to_string(op.n_out) +
                        " outside [" + std::to_string(tr.min_out) + ", " +
                        std::to_string(tr.max_out) + "]",
                    fn_id, r, oi);
      }
      if (static_cast<int>(op.n_regions) != tr.regions) {
        return fail(std::string("op ") + op_kind_name(op.kind) +
                        " has n_regions=" + std::to_string(op.n_regions) +
                        ", expected " + std::to_string(tr.regions),
                    fn_id, r, oi);
      }

      // Check all input ValueIds and SSA lexical dominance.
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (!check_type(v, fn_id, r, oi)) {
          return false;
        }
        if (is_bwd) {
          if ((*bwd_defs)[v.v]) {
            if (!in_scope[v.v]) {
              return fail("SSA dominance violation in Bwd: ValueId " +
                              std::to_string(v.v) + " used out of scope",
                          fn_id, r, oi);
            }
          } else if (!non_bwd_defs[v.v] && !has_adj_cell(f, v)) {
            return fail("undefined ValueId " + std::to_string(v.v) +
                            " referenced in Bwd",
                        fn_id, r, oi);
          }
        } else if (is_fwdbwd && is_cell_operand(op, k)) {
          const bool needs_cell =
              op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead ||
              (op.kind == OpKind::AdjAccum &&
               (adj_writes(op, k) ||
                (static_cast<AdjMode>(op.sub) == AdjMode::InsertPull &&
                 k == 1)));
          if (needs_cell) {
            if (!has_adj_cell(f, v)) {
              return fail("FwdBwd cell operand ValueId " + std::to_string(v.v) +
                              " has no valid adjoint cell",
                          fn_id, r, oi);
            }
          } else if (!defined[v.v] && !has_adj_cell(f, v)) {
            return fail("FwdBwd cell placeholder ValueId " +
                            std::to_string(v.v) + " not defined",
                        fn_id, r, oi);
          }
        } else if (is_fwdbwd && is_unused_primal_operand(m, op, k)) {
          if (!defined[v.v]) {
            return fail("FwdBwd unread primal placeholder ValueId " +
                            std::to_string(v.v) + " not defined",
                        fn_id, r, oi);
          }
        } else if (is_fwdbwd) {
          // Live value operands in FwdBwd must be lexically in scope, or
          // defined earlier in a sibling forward If branch within the same
          // enclosing scope (read by the matching reverse If branch).
          if (!in_scope[v.v] && !branch_in_scope[v.v]) {
            return fail("SSA dominance violation in FwdBwd: ValueId " +
                            std::to_string(v.v) +
                            " used before definition or out of scope",
                        fn_id, r, oi);
          }
        } else {
          if (!in_scope[v.v]) {
            return fail("SSA dominance violation: ValueId " +
                            std::to_string(v.v) +
                            " used before definition or "
                            "out of lexical scope",
                        fn_id, r, oi);
          }
        }
      }

      // Check all output ValueId bounds & types before op-specific rules.
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId y = m.out(op, k);
        if (!check_type(y, fn_id, r, oi)) {
          return false;
        }
      }

      // Op-specific invariants (exhaustive switch for -Werror=switch-enum).
      const bool compensated = (op.flags & kCompensated) != 0;
      const bool adj_overwrite = (op.flags & kAdjOverwrite) != 0;
      const bool keep_unread = (op.flags & kKeepUnread) != 0;
      if (compensated && !op_allows_compensated(op.kind)) {
        return fail(
            std::string(op_kind_name(op.kind)) + " cannot carry kCompensated",
            fn_id, r, oi);
      }
      if (adj_overwrite && compensated) {
        return fail("op cannot carry both kAdjOverwrite and kCompensated",
                    fn_id, r, oi);
      }
      if (adj_overwrite && op.kind != OpKind::AdjAccum &&
          !(op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub))) {
        return fail(
            std::string(op_kind_name(op.kind)) + " cannot carry kAdjOverwrite",
            fn_id, r, oi);
      }
      if (keep_unread && (op.n_out == 0 || op.kind == OpKind::Yield ||
                          op.kind == OpKind::For || op.kind == OpKind::While ||
                          op.kind == OpKind::If || op.kind == OpKind::Const ||
                          op.kind == OpKind::Arg || op.kind == OpKind::Rng ||
                          op.kind == OpKind::AdjRead)) {
        return fail(std::string(op_kind_name(op.kind)) +
                        " cannot carry kKeepUnread (requires non-control "
                        "value-producing op)",
                    fn_id, r, oi);
      }
      if (!verify_op_types(fn_id, r, oi, op)) return false;
      switch (op.kind) {
        case OpKind::Const: {
          const ValueId y = m.out(op, 0);
          const Type& t = m.types[y.v];
          const int64_t sz = t.size();
          if (sz < 0 || static_cast<size_t>(op.aux) + static_cast<size_t>(sz) >
                            m.pool.size()) {
            return fail("Const pool range [" + std::to_string(op.aux) + ", " +
                            std::to_string(static_cast<size_t>(op.aux) +
                                           static_cast<size_t>(sz)) +
                            ") out of pool bounds (" +
                            std::to_string(m.pool.size()) + ")",
                        fn_id, r, oi);
          }
          if (t.elem == Elem::I32) {
            for (int64_t k = 0; k < sz; ++k) {
              const double x = m.pool[op.aux + static_cast<size_t>(k)];
              if (!narrow<int32_t>(x).has_value()) {
                return fail("I32 Const element " + std::to_string(k) +
                                " is not a finite int32 value (" +
                                std::to_string(x) + ")",
                            fn_id, r, oi);
              }
            }
          } else if (t.elem == Elem::I1) {
            for (int64_t k = 0; k < sz; ++k) {
              const double x = m.pool[op.aux + static_cast<size_t>(k)];
              if (!(x == 0.0 || x == 1.0)) {
                return fail("I1 Const element " + std::to_string(k) +
                                " is not 0.0 or 1.0 (" + std::to_string(x) +
                                ")",
                            fn_id, r, oi);
              }
            }
          }
          break;
        }
        case OpKind::Unary:
          if (op.sub >= static_cast<uint16_t>(UnaryOp::Count_)) {
            return fail("invalid UnaryOp sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          break;
        case OpKind::Binary:
          if (op.sub >= static_cast<uint16_t>(BinaryOp::Count_)) {
            return fail("invalid BinaryOp sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          break;
        case OpKind::Ternary:
          if (op.sub >= static_cast<uint16_t>(TernaryOp::Count_)) {
            return fail("invalid TernaryOp sub " + std::to_string(op.sub),
                        fn_id, r, oi);
          }
          break;
        case OpKind::Cmp:
          if (op.sub >= static_cast<uint16_t>(CmpOp::Count_)) {
            return fail("invalid CmpOp sub " + std::to_string(op.sub), fn_id, r,
                        oi);
          }
          break;
        case OpKind::Reduce:
          if (op.sub >= static_cast<uint16_t>(ReduceOp::Count_)) {
            return fail("invalid ReduceOp sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          break;
        case OpKind::Cast:
          if (op.sub >= static_cast<uint16_t>(CastOp::Count_)) {
            return fail("invalid CastOp sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          break;
        case OpKind::CallKernel:
          if (!verify_call_kernel_site(fn_id, f, r, oi, op, compensated,
                                       adj_overwrite)) {
            return false;
          }
          break;
        case OpKind::Rng:
          if (op.aux >= m.sites.size()) {
            return fail("Rng SiteId " + std::to_string(op.aux) +
                            " out of bounds (sites=" +
                            std::to_string(m.sites.size()) + ")",
                        fn_id, r, oi);
          }
          if (op.sub >= kKernelCallCount) {
            return fail("invalid Rng KernelCall sub " + std::to_string(op.sub),
                        fn_id, r, oi);
          }
          break;
        case OpKind::Reject:
        case OpKind::FatalError:
        case OpKind::Print:
          if (op.aux >= m.messages.size()) {
            return fail(std::string(op_kind_name(op.kind)) + " message index " +
                            std::to_string(op.aux) +
                            " out of bounds (messages=" +
                            std::to_string(m.messages.size()) + ")",
                        fn_id, r, oi);
          }
          break;
        case OpKind::CheckIndex: {
          if (op.sub != 0 &&
              static_cast<size_t>(op.sub - 1) >= m.messages.size()) {
            return fail("CheckIndex message index " +
                            std::to_string(op.sub - 1) +
                            " out of bounds (messages=" +
                            std::to_string(m.messages.size()) + ")",
                        fn_id, r, oi);
          }
          if (m.types[m.in(op, 0).v].size() != 1) {
            return fail("CheckIndex input must be scalar", fn_id, r, oi);
          }
          const Type& out_t = m.types[m.out(op, 0).v];
          if (out_t.size() != 1 || out_t.elem != Elem::I32) {
            return fail("CheckIndex output must be scalar I32", fn_id, r, oi);
          }
          break;
        }
        case OpKind::Yield:
          if (is_body) {
            return fail("Yield is not allowed in function body region", fn_id,
                        r, oi);
          }
          if (pos + 1 != reg.ops.size()) {
            return fail("Yield must be the last op in its region", fn_id, r,
                        oi);
          }
          break;
        case OpKind::For: {
          const RegionId r0 = op.region_id(0);
          if (!verify_region(fn_id, f, r0, false, loop_depth + 1, visited_reg,
                             defined, in_scope, branch_in_scope, nullptr,
                             bwd_defs)) {
            return false;
          }
          const Region& body = m.regions[r0.v];
          if (body.ops.empty() || m.op(body.ops.back()).kind != OpKind::Yield) {
            return fail("For body region must end with Yield", fn_id, r0, oi);
          }
          const Op y = m.op(body.ops.back());
          if ((op.law & kForChunkReduce) != 0) {
            if ((op.law & kForBlock) == 0 || (op.law & kForReverse) != 0 ||
                (op.law & kLoopPushTrip) != 0 || op.n_out != 0) {
              return fail(
                  "kForChunkReduce requires forward kForBlock For without "
                  "kLoopPushTrip or carried outputs",
                  fn_id, r, oi);
            }
            if (!plan_block_loop(m, f, r0.v, nullptr)) {
              return fail(
                  "kForChunkReduce requires a block-planner-eligible For body",
                  fn_id, r, oi);
            }
          }
          if ((op.law & kForRowPanel) != 0 &&
              ((op.law & (kForReverse | kLoopPushTrip | kForBlock |
                          kForChunkReduce)) != 0 ||
               op.n_out != 0 || op.n_regions != 1)) {
            return fail(
                "kForRowPanel requires forward For with n_out=0, n_regions=1, "
                "and no kForReverse/kLoopPushTrip/kForBlock/kForChunkReduce",
                fn_id, r, oi);
          }
          if ((op.law & kForReverse) != 0) {
            if (stage == IrStage::High) {
              return fail("kForReverse For is illegal in stage High", fn_id, r,
                          oi);
            }
            if (op.n_in != 1 || op.n_out != 0) {
              return fail("kForReverse For must have n_in=1, n_out=0", fn_id, r,
                          oi);
            }
            if (!body.args.empty()) {
              return fail("kForReverse For body must have 0 args", fn_id, r0,
                          oi);
            }
            if (y.n_in != 0) {
              return fail("kForReverse For Yield must have 0 operands", fn_id,
                          r0, body.ops.back());
            }
            if ((op.law & kForBlock) != 0 && op.aux != 0 &&
                op.aux - 1 >= m.regions.size()) {
              return fail(
                  "kForReverse kForBlock forward body RegionId out of "
                  "range",
                  fn_id, r, oi);
            }
          } else {
            if (op.n_in < 2) {
              return fail("forward For must have n_in >= 2 (lo, hi)", fn_id, r,
                          oi);
            }
            const int n_carry = static_cast<int>(op.n_in) - 2;
            if (static_cast<int>(op.n_out) != n_carry) {
              return fail("For n_out (" + std::to_string(op.n_out) +
                              ") must equal n_in - 2 (" +
                              std::to_string(n_carry) + ")",
                          fn_id, r, oi);
            }
            if (body.args.size() != static_cast<size_t>(1 + n_carry)) {
              return fail("For body arg count (" +
                              std::to_string(body.args.size()) +
                              ") must equal 1 + n_carry (" +
                              std::to_string(1 + n_carry) + ")",
                          fn_id, r0, oi);
            }
            if (m.types[body.args[0].v].elem != Elem::I32 ||
                m.types[body.args[0].v].size() != 1) {
              return fail("For induction variable must be scalar I32", fn_id,
                          r0, oi);
            }
            if (static_cast<int>(y.n_in) != n_carry) {
              return fail("For Yield arity (" + std::to_string(y.n_in) +
                              ") must equal n_carry (" +
                              std::to_string(n_carry) + ")",
                          fn_id, r0, body.ops.back());
            }
            for (int k = 0; k < n_carry; ++k) {
              const ValueId init_v = m.in(op, 2 + k);
              const ValueId arg_v = body.args[static_cast<size_t>(1 + k)];
              const ValueId yld_v = m.in(y, k);
              const ValueId out_v = m.out(op, k);
              if (!verify_yield_types(fn_id, r0, oi, "For init/arg", init_v,
                                      arg_v) ||
                  !verify_yield_types(fn_id, r0, body.ops.back(),
                                      "For yield/out", yld_v, out_v) ||
                  !verify_yield_types(fn_id, r, oi, "For init/out", init_v,
                                      out_v)) {
                return false;
              }
            }
          }
          if ((op.law & kForBlock) != 0) {
            if ((op.law & kForReverse) == 0 &&
                (op.n_out != 0 || body.args.size() != 1)) {
              return fail(
                  "forward kForBlock For must have n_out=0 and a single iv "
                  "region arg",
                  fn_id, r, oi);
            }
            std::vector<RegionId> stack{r0};
            while (!stack.empty()) {
              const RegionId cur = stack.back();
              stack.pop_back();
              for (OpId boi : m.regions[cur.v].ops) {
                const Op bop = m.op(boi);
                if (bop.kind == OpKind::For || bop.kind == OpKind::While) {
                  return fail("kForBlock For body cannot contain nested loop",
                              fn_id, cur, boi);
                }
                if (bop.kind == OpKind::Print || bop.kind == OpKind::Rng ||
                    bop.kind == OpKind::FatalError) {
                  return fail(
                      "kForBlock For body cannot contain Print, Rng, or "
                      "FatalError",
                      fn_id, cur, boi);
                }
                if (bop.kind == OpKind::CallKernel &&
                    bop.aux < m.sites.size() &&
                    (m.sites[bop.aux].stateful ||
                     m.sites[bop.aux].make_state != nullptr)) {
                  return fail(
                      "kForBlock For body cannot contain stateful CallKernel",
                      fn_id, cur, boi);
                }
                if (bop.kind == OpKind::AdjZero &&
                    ((bop.law & kAdjZeroPrefix) != 0 ||
                     (bop.n_in >= 1 && m.types[m.in(bop, 0).v].size() != 1))) {
                  return fail(
                      "kForBlock For body AdjZero must target scalar cell only",
                      fn_id, cur, boi);
                }
                for (int k = 0; k < bop.n_out; ++k) {
                  if (m.types[m.out(bop, k).v].size() != 1) {
                    return fail(
                        "kForBlock For body ops must produce scalar outputs "
                        "only",
                        fn_id, cur, boi);
                  }
                }
                for (int k = 0; k < bop.n_regions; ++k)
                  stack.push_back(bop.region_id(k));
              }
            }
          }
          break;
        }
        case OpKind::While: {
          const RegionId rb_id = op.region_id(0);
          const RegionId ra_id = op.region_id(1);
          if (!verify_region(fn_id, f, rb_id, false, loop_depth + 1,
                             visited_reg, defined, in_scope, branch_in_scope,
                             nullptr, bwd_defs) ||
              !verify_region(fn_id, f, ra_id, false, loop_depth + 1,
                             visited_reg, defined, in_scope, branch_in_scope,
                             nullptr, bwd_defs)) {
            return false;
          }
          const Region& rb = m.regions[rb_id.v];
          const Region& ra = m.regions[ra_id.v];
          if (rb.ops.empty() || m.op(rb.ops.back()).kind != OpKind::Yield) {
            return fail("While before region must end with Yield", fn_id, rb_id,
                        oi);
          }
          if (ra.ops.empty() || m.op(ra.ops.back()).kind != OpKind::Yield) {
            return fail("While after region must end with Yield", fn_id, ra_id,
                        oi);
          }
          const Op yb = m.op(rb.ops.back());
          const Op ya = m.op(ra.ops.back());
          if (rb.args.size() != op.n_in) {
            return fail("While before region arg count mismatch", fn_id, rb_id,
                        oi);
          }
          if (yb.n_in != static_cast<uint16_t>(1 + op.n_out)) {
            return fail("While before Yield arity mismatch", fn_id, rb_id,
                        rb.ops.back());
          }
          if (m.types[m.in(yb, 0).v].size() != 1) {
            return fail("While condition must be scalar", fn_id, rb_id,
                        rb.ops.back());
          }
          if (ra.args.size() != op.n_out) {
            return fail("While after region arg count mismatch", fn_id, ra_id,
                        oi);
          }
          if (ya.n_in != op.n_in) {
            return fail("While after Yield arity mismatch", fn_id, ra_id,
                        ra.ops.back());
          }
          for (int k = 0; k < op.n_in; ++k) {
            if (!verify_yield_types(fn_id, rb_id, oi, "While init/before-arg",
                                    m.in(op, k),
                                    rb.args[static_cast<size_t>(k)]) ||
                !verify_yield_types(fn_id, ra_id, ra.ops.back(),
                                    "While after-yield/before-arg", m.in(ya, k),
                                    rb.args[static_cast<size_t>(k)])) {
              return false;
            }
          }
          for (int j = 0; j < op.n_out; ++j) {
            if (!verify_yield_types(fn_id, rb_id, rb.ops.back(),
                                    "While before-yield/out", m.in(yb, 1 + j),
                                    m.out(op, j)) ||
                !verify_yield_types(fn_id, ra_id, oi, "While after-arg/out",
                                    ra.args[static_cast<size_t>(j)],
                                    m.out(op, j))) {
              return false;
            }
          }
          break;
        }
        case OpKind::If: {
          if (m.types[m.in(op, 0).v].size() != 1) {
            return fail("If condition must be scalar", fn_id, r, oi);
          }
          std::vector<ValueId> branch_defs;
          for (int br = 0; br < 2; ++br) {
            const RegionId br_id = op.region_id(br);
            if (!verify_region(fn_id, f, br_id, false, loop_depth, visited_reg,
                               defined, in_scope, branch_in_scope, &branch_defs,
                               bwd_defs)) {
              return false;
            }
            const Region& br_reg = m.regions[br_id.v];
            if (!br_reg.args.empty()) {
              return fail("If branch region must have 0 args", fn_id, br_id,
                          oi);
            }
            if (br_reg.ops.empty() ||
                m.op(br_reg.ops.back()).kind != OpKind::Yield) {
              return fail("If branch region must end with Yield", fn_id, br_id,
                          oi);
            }
            const Op y = m.op(br_reg.ops.back());
            if (y.n_in != op.n_out) {
              return fail("If branch Yield arity (" + std::to_string(y.n_in) +
                              ") must equal If n_out (" +
                              std::to_string(op.n_out) + ")",
                          fn_id, br_id, br_reg.ops.back());
            }
            for (int k = 0; k < op.n_out; ++k) {
              if (!verify_yield_types(fn_id, br_id, br_reg.ops.back(),
                                      "If branch yield/out", m.in(y, k),
                                      m.out(op, k))) {
                return false;
              }
            }
          }
          for (ValueId bv : branch_defs) record_branch_def(bv);
          break;
        }
        case OpKind::TapePopF64:
        case OpKind::TapePopBit:
        case OpKind::TapePopTrip:
          if (f.multi_sweep) {
            return fail(std::string("multi_sweep function cannot use ") +
                            op_kind_name(op.kind) + " (must use TapeRead*)",
                        fn_id, r, oi);
          }
          break;
        case OpKind::AdjZero:
          if (op.law & kAdjZeroPrefix) {
            if (op.n_in != 0 || (op.law & kInsertRun) != 0 ||
                static_cast<int64_t>(op.aux) > f.n_adj) {
              return fail("malformed kAdjZeroPrefix AdjZero", fn_id, r, oi);
            }
            break;
          }
          if (op.n_in < 1 || !has_adj_cell(f, m.in(op, 0))) {
            return fail("AdjZero operand 0 has no valid adjoint cell", fn_id, r,
                        oi);
          }
          if (op.law & kAdjZeroRange) {
            if (op.n_in != 3 || (op.law & kInsertRun) != 0 ||
                m.type(m.in(op, 1)).size() != 1 ||
                m.type(m.in(op, 2)).size() != 1) {
              return fail("malformed kAdjZeroRange AdjZero", fn_id, r, oi);
            }
            break;
          }
          if (op.law & kInsertRun) {
            if (op.n_in != 2 || m.type(m.in(op, 1)).size() != 1 ||
                op.aux == 0 || (int64_t)op.aux > m.type(m.in(op, 0)).size()) {
              return fail("malformed kInsertRun AdjZero", fn_id, r, oi);
            }
          }
          break;
        case OpKind::AdjRead:
          if (op.n_in < 1 || !has_adj_cell(f, m.in(op, 0))) {
            return fail("AdjRead operand 0 has no valid adjoint cell", fn_id, r,
                        oi);
          }
          break;
        case OpKind::AdjAccum: {
          if (!verify_adj_mode(fn_id, f, r, oi, op)) return false;
          bool any_comp = false;
          for (int k = 0; k < op.n_in; ++k) {
            if (!adj_writes(op, k)) continue;
            const ValueId target = m.in(op, k);
            if (!has_adj_cell(f, target)) {
              return fail("AdjAccum written operand " + std::to_string(k) +
                              " has no valid adjoint cell",
                          fn_id, r, oi);
            }
            if (has_comp_cell(f, target)) any_comp = true;
          }
          if (compensated && !any_comp) {
            return fail(
                "kCompensated AdjAccum has no target with valid "
                "comp_cell",
                fn_id, r, oi);
          }
          if (adj_overwrite) {
            if (!adj_accum_supports_overwrite(op)) {
              return fail("AdjAccum mode does not support kAdjOverwrite", fn_id,
                          r, oi);
            }
            const AdjOpEffects eff =
                decode_adj_op_effects(m, f, cur_cell_len, op);
            if (eff.writes.empty()) {
              return fail("kAdjOverwrite AdjAccum writes no adjoint cell",
                          fn_id, r, oi);
            }
            if (!eff.can_overwrite) {
              return fail(
                  "kAdjOverwrite AdjAccum lacks distinct full-cell write "
                  "coverage",
                  fn_id, r, oi);
            }
          }
          break;
        }
        case OpKind::TargetAdd:
          // kCompensated is legal on TargetAdd (uses IrFrame::lp_comp).
          break;
        case OpKind::Insert:
          if (op.law & kInsertSkipBase) {
            if (op.n_in != 3 || (op.law & (kInsertRun | kInsertSaveOld)) != 0 ||
                m.type(m.in(op, 0)).size() < 1) {
              return fail("malformed kInsertSkipBase Insert", fn_id, r, oi);
            }
          }
          if (op.law & kInsertRun) {
            if (op.n_in != 3 || m.type(m.in(op, 1)).size() != 1 ||
                m.type(m.in(op, 2)).size() < 1 ||
                m.type(m.in(op, 2)).size() > m.type(m.in(op, 0)).size()) {
              return fail("malformed kInsertRun Insert", fn_id, r, oi);
            }
          }
          break;
        case OpKind::Gather:
          if (!(op.law & kGatherRun) && op.n_in == 2 && op.n_out == 1) {
            const Type idx_t = m.type(m.in(op, 1));
            const Type out_t = m.type(m.out(op, 0));
            if (idx_t.size() != out_t.size()) {
              return fail("Gather index length does not match output length",
                          fn_id, r, oi);
            }
          }
          break;
        case OpKind::Arg:
        case OpKind::Select:
        case OpKind::Extract:
        case OpKind::ScatterAdd:
        case OpKind::Broadcast:
        case OpKind::Reshape:
        case OpKind::Concat:
        case OpKind::Copy:
        case OpKind::DotRun:
        case OpKind::TapePushF64:
        case OpKind::TapePushBit:
        case OpKind::TapePushTrip:
        case OpKind::TapeReadF64:
        case OpKind::TapeReadBit:
        case OpKind::TapeReadTrip:
          break;
        case OpKind::CustomVjp: {
          // Inputs: aux differentiable arguments, then one primal result
          // per output. The pullback takes one adjoint per output and
          // yields one adjoint per differentiable argument.
          const int n_diff = static_cast<int>(op.aux);
          if (n_diff < 1 || n_diff + op.n_out != op.n_in) {
            return fail(
                "CustomVjp needs aux >= 1 differentiable arguments "
                "and one primal result per output",
                fn_id, r, oi);
          }
          for (int k = 0; k < op.n_out; ++k)
            if (!verify_yield_types(fn_id, r, oi, "CustomVjp primal/out",
                                    m.in(op, n_diff + k), m.out(op, k))) {
              return false;
            }
          const RegionId pb_id = op.region_id(0);
          std::vector<ValueId> branch_defs;
          if (!verify_region(fn_id, f, pb_id, false, loop_depth, visited_reg,
                             defined, in_scope, branch_in_scope, &branch_defs,
                             bwd_defs)) {
            return false;
          }
          const Region& pb = m.regions[pb_id.v];
          if (pb.args.size() != static_cast<size_t>(op.n_out)) {
            return fail("CustomVjp pullback needs one argument per output",
                        fn_id, pb_id, oi);
          }
          for (int k = 0; k < op.n_out; ++k)
            if (!verify_yield_types(fn_id, pb_id, oi, "CustomVjp out/adjoint",
                                    m.out(op, k),
                                    pb.args[static_cast<size_t>(k)])) {
              return false;
            }
          if (pb.ops.empty() || m.op(pb.ops.back()).kind != OpKind::Yield ||
              m.op(pb.ops.back()).n_in != n_diff) {
            return fail(
                "CustomVjp pullback must end with a Yield of one "
                "adjoint per differentiable argument",
                fn_id, pb_id, oi);
          }
          const Op y = m.op(pb.ops.back());
          for (int k = 0; k < n_diff; ++k)
            if (!verify_yield_types(fn_id, pb_id, pb.ops.back(),
                                    "CustomVjp argument/adjoint", m.in(op, k),
                                    m.in(y, k))) {
              return false;
            }
          // A reverse sweep runs the pullback: it computes, and only that.
          std::vector<RegionId> stack{pb_id};
          while (!stack.empty()) {
            const RegionId cur = stack.back();
            stack.pop_back();
            for (OpId inner : m.regions[cur.v].ops) {
              const Op x = m.op(inner);
              const uint16_t t = op_traits(x.kind).traits;
              if (x.kind == OpKind::CustomVjp ||
                  (t & (kTraitSideEffect | kTraitWritesAdj | kTraitReadsTape |
                        kTraitNonDet)) != 0) {
                return fail(std::string("CustomVjp pullback cannot hold ") +
                                op_kind_name(x.kind),
                            fn_id, cur, inner);
              }
              for (int k = 0; k < x.n_regions; ++k)
                stack.push_back(x.region_id(k));
            }
          }
          for (ValueId bv : branch_defs) record_branch_def(bv);
          break;
        }
        case OpKind::Count_:
          return fail("invalid OpKind::Count_", fn_id, r, oi);
      }

      // Define op outputs into current lexical scope.
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId y = m.out(op, k);
        if (!is_bwd && defined[y.v]) {
          return fail("SSA violation: ValueId " + std::to_string(y.v) +
                          " defined more than once",
                      fn_id, r, oi);
        }
        defined[y.v] = 1;
        in_scope[y.v] = 1;
        if (commit_branch_defs) record_branch_def(y);
        scope_vals.push_back(y);
      }
    }

    if (is_body) {
      for (ValueId res : f.results) {
        if (!check_type(res, fn_id, r, {})) {
          return false;
        }
        if (is_bwd) {
          if ((*bwd_defs)[res.v] && !in_scope[res.v]) {
            return fail("function result ValueId " + std::to_string(res.v) +
                            " not in body scope",
                        fn_id, r);
          }
        } else if (!in_scope[res.v]) {
          return fail("function result ValueId " + std::to_string(res.v) +
                          " not defined in body scope",
                      fn_id, r);
        }
      }
    }

    return true;
  }

  bool verify_one_function(FuncId fn_id) {
    if (!fn_id.valid() || fn_id.v >= m.functions.size())
      return fail("FuncId " + std::to_string(fn_id.v) + " out of range", fn_id);
    const Function& f = m.functions[fn_id.v];
    if (!f.body.valid() || f.body.v >= m.regions.size())
      return fail("function body RegionId " + std::to_string(f.body.v) +
                      " out of range",
                  fn_id, f.body);
    if (!f.param_active.empty() && f.param_active.size() != f.params.size())
      return fail("param_active size mismatch", fn_id, f.body);

    if (stage != IrStage::High) {
      if (!f.val_to_adj_cell.empty()) {
        if (f.adj_cell_offset.size() != f.n_adj_cells)
          return fail("adj_cell_offset size (" +
                          std::to_string(f.adj_cell_offset.size()) +
                          ") != n_adj_cells (" + std::to_string(f.n_adj_cells) +
                          ")",
                      fn_id, f.body);
        if (f.n_adj < 0) return fail("negative n_adj", fn_id, f.body);
        for (uint32_t c : f.val_to_adj_cell) {
          if (c != kNone && c >= f.n_adj_cells)
            return fail("val_to_adj_cell entry " + std::to_string(c) +
                            " >= n_adj_cells (" +
                            std::to_string(f.n_adj_cells) + ")",
                        fn_id, f.body);
        }
        for (uint32_t c = 0; c < f.n_adj_cells; ++c) {
          if (f.adj_cell_offset[c] < 0 || f.adj_cell_offset[c] > f.n_adj)
            return fail(
                "adj_cell_offset[" + std::to_string(c) + "] out of [0, n_adj]",
                fn_id, f.body);
        }
      }
      if (!f.comp_cell.empty()) {
        if (f.comp_cell.size() > f.n_adj_cells)
          return fail("comp_cell size (" + std::to_string(f.comp_cell.size()) +
                          ") > n_adj_cells (" + std::to_string(f.n_adj_cells) +
                          ")",
                      fn_id, f.body);
        for (uint32_t cc : f.comp_cell) {
          if (cc != kNone && cc >= f.n_adj_cells)
            return fail("comp_cell entry " + std::to_string(cc) +
                            " >= n_adj_cells (" +
                            std::to_string(f.n_adj_cells) + ")",
                        fn_id, f.body);
        }
      }
    }

    std::vector<uint8_t> defined(m.types.size(), 0);
    std::vector<uint8_t> in_scope(m.types.size(), 0);
    std::vector<uint8_t> branch_in_scope(m.types.size(), 0);
    for (ValueId p : f.params) {
      if (!check_type(p, fn_id, f.body, {})) return false;
      if (defined[p.v])
        return fail(
            "duplicate function parameter ValueId " + std::to_string(p.v),
            fn_id, f.body);
      defined[p.v] = 1;
      in_scope[p.v] = 1;
    }

    std::vector<uint8_t> bwd_defs;
    if (f.role == FunctionRole::Bwd) {
      build_non_bwd_defs();
      bwd_defs.assign(m.types.size(), 0);
      for (ValueId p : f.params) bwd_defs[p.v] = 1;
      std::vector<uint8_t> pre_visited(m.regions.size(), 0);
      if (!collect_bwd_defs(fn_id, f.body, pre_visited, bwd_defs)) return false;
    }

    cur_cell_len = (stage != IrStage::High && f.n_adj_cells > 0)
                       ? compute_adj_cell_lengths(m, f)
                       : std::vector<int64_t>{};

    if (stage != IrStage::High && !verify_adj_layout(fn_id, f)) return false;

    std::vector<uint8_t> visited_reg(m.regions.size(), 0);
    if (!verify_region(fn_id, f, f.body, true, 0, visited_reg, defined,
                       in_scope, branch_in_scope, nullptr,
                       f.role == FunctionRole::Bwd ? &bwd_defs : nullptr))
      return false;

    if (stage != IrStage::High &&
        (f.role == FunctionRole::Bwd || f.role == FunctionRole::FwdBwd) &&
        f.n_adj_entry >= 0 && f.n_adj_cells > 0) {
      if (!verify_adj_definite_init(fn_id, f)) return false;
    }
    return true;
  }

  // Validates adjoint cell end bounds, non-overlap, and comp_cell invariants
  // (F13).
  bool verify_adj_layout(FuncId fn_id, const Function& f) {
    if (f.n_adj_cells == 0 || f.val_to_adj_cell.empty()) return true;
    struct CellSpan {
      int64_t lo;
      int64_t hi;
      uint32_t cell;
    };
    std::vector<CellSpan> spans;
    spans.reserve(f.n_adj_cells);
    for (uint32_t c = 0; c < f.n_adj_cells; ++c) {
      const int64_t len = cur_cell_len[c];
      const int64_t off = f.adj_cell_offset[c];
      if (len < 0 || off < 0 || len > f.n_adj - off) {
        return fail("adjoint cell " + std::to_string(c) + " range [" +
                        std::to_string(off) + ", +" + std::to_string(len) +
                        ") exceeds n_adj (" + std::to_string(f.n_adj) + ")",
                    fn_id, f.body);
      }
      if (len > 0) spans.push_back({off, off + len, c});
    }
    std::sort(spans.begin(), spans.end(),
              [](const CellSpan& a, const CellSpan& b) {
                return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
              });
    for (size_t i = 1; i < spans.size(); ++i) {
      if (spans[i - 1].hi > spans[i].lo) {
        return fail("adjoint cells " + std::to_string(spans[i - 1].cell) +
                        " and " + std::to_string(spans[i].cell) + " overlap",
                    fn_id, f.body);
      }
    }
    for (uint32_t c = 0; c < f.comp_cell.size() && c < f.n_adj_cells; ++c) {
      const uint32_t cc = f.comp_cell[c];
      if (cc == kNone) continue;
      if (cc == c) {
        return fail(
            "comp_cell[" + std::to_string(c) + "] cannot reference itself",
            fn_id, f.body);
      }
      if (cur_cell_len[cc] != cur_cell_len[c]) {
        return fail("comp_cell[" + std::to_string(c) + "] length (" +
                        std::to_string(cur_cell_len[cc]) +
                        ") != partner length (" +
                        std::to_string(cur_cell_len[c]) + ")",
                    fn_id, f.body);
      }
    }
    return true;
  }

  // Validates tape push/pop pairing across Fwd/Bwd pairs and within FwdBwd
  // functions (F05).
  bool verify_tape_pairing() {
    struct TapeEv {
      enum Kind : uint8_t { F64, Bit, Trip, If, For, While } kind;
      int64_t f64_len = 0;
      bool has_flag = false;  // kIfPushBit on If; kLoopPushTrip on For/While.
      std::vector<TapeEv> a;
      std::vector<TapeEv> b;
      bool pre_rev = false;  // True for unpacked While reverse loop body.
    };
    auto append_ev = [](std::vector<TapeEv>& out, TapeEv ev) {
      if (ev.kind == TapeEv::F64) {
        if (ev.f64_len <= 0) return;
        if (!out.empty() && out.back().kind == TapeEv::F64) {
          out.back().f64_len += ev.f64_len;
          return;
        }
      }
      out.push_back(std::move(ev));
    };
    auto sum_operands = [&](const Op& op, bool is_out) -> int64_t {
      int64_t total = 0;
      const int n = is_out ? op.n_out : op.n_in;
      for (int k = 0; k < n; ++k) {
        const ValueId v = is_out ? m.out(op, k) : m.in(op, k);
        if (v.valid() && v.v < m.types.size()) total += m.types[v.v].size();
      }
      return total;
    };
    auto insert_save_len = [&](const Op& op) -> int64_t {
      if (op.law & kInsertRun) return m.types[m.in(op, 2).v].size();
      if (op.n_in == 3 && m.types[m.in(op, 1).v].rank >= 1)
        return m.types[m.in(op, 1).v].size();
      return 1;
    };
    auto collect_pushes = [&](auto&& self, RegionId r,
                              std::vector<TapeEv>& out) -> void {
      for (OpId oi : m.regions[r.v].ops) {
        const Op op = m.op(oi);
        switch (op.kind) {
          case OpKind::TapePushF64:
            append_ev(out,
                      {TapeEv::F64, sum_operands(op, false), false, {}, {}});
            break;
          case OpKind::TapePushBit:
            append_ev(out, {TapeEv::Bit, 0, false, {}, {}});
            break;
          case OpKind::TapePushTrip:
            append_ev(out, {TapeEv::Trip, 0, false, {}, {}});
            break;
          case OpKind::Insert:
            if (op.law & kInsertSaveOld)
              append_ev(out, {TapeEv::F64, insert_save_len(op), false, {}, {}});
            break;
          case OpKind::CallKernel:
            if (op.sub ==
                    static_cast<uint16_t>(KernelCall::ForwardSaveScratch) &&
                op.aux < m.sites.size() && m.sites[op.aux].scratch_len > 0) {
              append_ev(
                  out,
                  {TapeEv::F64, m.sites[op.aux].scratch_len, false, {}, {}});
            }
            break;
          case OpKind::If: {
            const bool push_bit = (op.law & kIfPushBit) != 0;
            std::vector<TapeEv> t, e;
            self(self, op.region_id(0), t);
            self(self, op.region_id(1), e);
            if (push_bit || !t.empty() || !e.empty())
              append_ev(out,
                        {TapeEv::If, 0, push_bit, std::move(t), std::move(e)});
            break;
          }
          case OpKind::For: {
            const bool push_trip = (op.law & kLoopPushTrip) != 0;
            std::vector<TapeEv> body;
            self(self, op.region_id(0), body);
            if (push_trip || !body.empty())
              append_ev(out, {TapeEv::For, 0, push_trip, std::move(body), {}});
            break;
          }
          case OpKind::While: {
            const bool push_trip = (op.law & kLoopPushTrip) != 0;
            std::vector<TapeEv> wb, wa;
            self(self, op.region_id(0), wb);
            self(self, op.region_id(1), wa);
            if (push_trip || !wb.empty() || !wa.empty())
              append_ev(out, {TapeEv::While, 0, push_trip, std::move(wb),
                              std::move(wa)});
            break;
          }
          case OpKind::Const:
          case OpKind::Arg:
          case OpKind::Unary:
          case OpKind::Binary:
          case OpKind::Ternary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast:
          case OpKind::Extract:
          case OpKind::Gather:
          case OpKind::ScatterAdd:
          case OpKind::Broadcast:
          case OpKind::Reshape:
          case OpKind::Concat:
          case OpKind::Reduce:
          case OpKind::Yield:
          case OpKind::TargetAdd:
          case OpKind::Reject:
          case OpKind::FatalError:
          case OpKind::Print:
          case OpKind::Rng:
          case OpKind::TapePopF64:
          case OpKind::TapePopBit:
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
          case OpKind::Count_:
            break;
        }
      }
    };
    auto collect_pops = [&](auto&& self, RegionId r,
                            std::vector<TapeEv>& out) -> void {
      for (OpId oi : m.regions[r.v].ops) {
        const Op op = m.op(oi);
        switch (op.kind) {
          case OpKind::TapePopF64:
          case OpKind::TapeReadF64:
            append_ev(out,
                      {TapeEv::F64, sum_operands(op, true), false, {}, {}});
            break;
          case OpKind::TapePopBit:
          case OpKind::TapeReadBit:
            append_ev(out, {TapeEv::Bit, 0, false, {}, {}});
            break;
          case OpKind::TapePopTrip:
          case OpKind::TapeReadTrip:
            append_ev(out, {TapeEv::Trip, 0, false, {}, {}});
            break;
          case OpKind::CallKernel:
            if (is_backward_kernel_call(op.sub) && op.aux < m.sites.size() &&
                m.sites[op.aux].scratch_len > 0) {
              append_ev(
                  out,
                  {TapeEv::F64, m.sites[op.aux].scratch_len, false, {}, {}});
            }
            break;
          case OpKind::If: {
            std::vector<TapeEv> t, e;
            self(self, op.region_id(0), t);
            self(self, op.region_id(1), e);
            if (!t.empty() || !e.empty())
              append_ev(out,
                        {TapeEv::If, 0, false, std::move(t), std::move(e)});
            break;
          }
          case OpKind::For: {
            std::vector<TapeEv> body;
            self(self, op.region_id(0), body);
            if (!body.empty())
              append_ev(out, {TapeEv::For, 0, false, std::move(body), {}});
            break;
          }
          case OpKind::While: {
            std::vector<TapeEv> wb, wa;
            self(self, op.region_id(0), wb);
            self(self, op.region_id(1), wa);
            if (!wb.empty() || !wa.empty())
              append_ev(
                  out, {TapeEv::While, 0, false, std::move(wb), std::move(wa)});
            break;
          }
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
          case OpKind::Reduce:
          case OpKind::Yield:
          case OpKind::TargetAdd:
          case OpKind::Reject:
          case OpKind::FatalError:
          case OpKind::Print:
          case OpKind::Rng:
          case OpKind::TapePushF64:
          case OpKind::TapePushBit:
          case OpKind::TapePushTrip:
          case OpKind::AdjAccum:
          case OpKind::AdjZero:
          case OpKind::AdjRead:
          case OpKind::Copy:
          case OpKind::CheckIndex:
          case OpKind::DotRun:
          case OpKind::CustomVjp:
          case OpKind::Count_:
            break;
        }
      }
    };
    auto reverse_stream =
        [&](auto&& self,
            const std::vector<TapeEv>& fwd) -> std::vector<TapeEv> {
      std::vector<TapeEv> rev;
      for (auto it = fwd.rbegin(); it != fwd.rend(); ++it) {
        if (it->kind == TapeEv::If) {
          // gen_if pops kIfPushBit before branching into the reversed arms.
          if (it->has_flag) append_ev(rev, {TapeEv::Bit, 0, false, {}, {}});
          std::vector<TapeEv> rt = self(self, it->a);
          std::vector<TapeEv> re = self(self, it->b);
          if (!rt.empty() || !re.empty())
            append_ev(rev,
                      {TapeEv::If, 0, false, std::move(rt), std::move(re)});
        } else if (it->kind == TapeEv::For) {
          // gen_for pops kLoopPushTrip before running the reversed loop.
          if (it->has_flag) append_ev(rev, {TapeEv::Trip, 0, false, {}, {}});
          std::vector<TapeEv> rb = self(self, it->a);
          if (!rb.empty())
            append_ev(rev, {TapeEv::For, 0, false, std::move(rb), {}});
        } else if (it->kind == TapeEv::While) {
          // gen_while pops kLoopPushTrip, then runs Bwd(before_n), then
          // For(n) { Bwd(after_i); Bwd(before_i); }.
          if (it->has_flag) append_ev(rev, {TapeEv::Trip, 0, false, {}, {}});
          std::vector<TapeEv> rb = self(self, it->a);
          std::vector<TapeEv> ra = self(self, it->b);
          for (auto& e : rb) append_ev(rev, e);
          std::vector<TapeEv> loop_body;
          for (auto& e : ra) append_ev(loop_body, e);
          for (auto& e : self(self, it->a)) append_ev(loop_body, e);
          if (!loop_body.empty())
            append_ev(rev, {TapeEv::For, 0, false, std::move(loop_body), {}});
        } else {
          append_ev(rev, *it);
        }
      }
      return rev;
    };
    auto describe_stream = [&](auto&& self,
                               const std::vector<TapeEv>& s) -> std::string {
      std::string out = "[";
      for (size_t i = 0; i < s.size(); ++i) {
        if (i) out += ", ";
        switch (s[i].kind) {
          case TapeEv::F64:
            out += "F64(" + std::to_string(s[i].f64_len) + ")";
            break;
          case TapeEv::Bit:
            out += "Bit";
            break;
          case TapeEv::Trip:
            out += "Trip";
            break;
          case TapeEv::If:
            out += "If(" + self(self, s[i].a) + ", " + self(self, s[i].b) + ")";
            break;
          case TapeEv::For:
            out += "For(" + self(self, s[i].a) + ")";
            break;
          case TapeEv::While:
            out +=
                "While(" + self(self, s[i].a) + ", " + self(self, s[i].b) + ")";
            break;
        }
      }
      out += "]";
      return out;
    };
    auto streams_equal = [&](auto&& self, const std::vector<TapeEv>& a,
                             const std::vector<TapeEv>& b,
                             std::string* why) -> bool {
      if (a.size() != b.size()) {
        *why = "tape event count mismatch (expected " +
               std::to_string(a.size()) + " " +
               describe_stream(describe_stream, a) + ", got " +
               std::to_string(b.size()) + " " +
               describe_stream(describe_stream, b) + ")";
        return false;
      }
      for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].kind != b[i].kind) {
          *why = "tape event kind mismatch at position " + std::to_string(i);
          return false;
        }
        if (a[i].kind == TapeEv::F64 && a[i].f64_len != b[i].f64_len) {
          *why = "tape f64 length mismatch at position " + std::to_string(i) +
                 " (pushed " + std::to_string(a[i].f64_len) + ", popped " +
                 std::to_string(b[i].f64_len) + ")";
          return false;
        }
        if (!self(self, a[i].a, b[i].a, why) ||
            !self(self, a[i].b, b[i].b, why)) {
          return false;
        }
      }
      return true;
    };

    std::vector<uint32_t> fwds, bwds, fwdbwds;
    for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size());
         ++fi) {
      const FunctionRole r = m.functions[fi].role;
      if (r == FunctionRole::Fwd)
        fwds.push_back(fi);
      else if (r == FunctionRole::Bwd)
        bwds.push_back(fi);
      else if (r == FunctionRole::FwdBwd)
        fwdbwds.push_back(fi);
    }

    // Filter a tape event tree down to one independent tape stack (F64, Bit,
    // or Trip) while keeping control-flow structure intact.
    auto filter_channel = [&](auto&& self, const std::vector<TapeEv>& src,
                              TapeEv::Kind chan) -> std::vector<TapeEv> {
      std::vector<TapeEv> out;
      for (const TapeEv& ev : src) {
        if (ev.kind == chan) {
          append_ev(out, ev);
        } else if (ev.kind == TapeEv::If) {
          const bool keep_flag = (chan == TapeEv::Bit) && ev.has_flag;
          std::vector<TapeEv> a = self(self, ev.a, chan);
          std::vector<TapeEv> b = self(self, ev.b, chan);
          if (keep_flag || !a.empty() || !b.empty())
            append_ev(out,
                      {TapeEv::If, 0, keep_flag, std::move(a), std::move(b)});
        } else if (ev.kind == TapeEv::For || ev.kind == TapeEv::While) {
          const bool keep_flag = (chan == TapeEv::Trip) && ev.has_flag;
          std::vector<TapeEv> a = self(self, ev.a, chan);
          std::vector<TapeEv> b = self(self, ev.b, chan);
          if (keep_flag || !a.empty() || !b.empty()) {
            TapeEv f{ev.kind, 0, keep_flag, std::move(a), std::move(b)};
            f.pre_rev = ev.pre_rev;
            append_ev(out, std::move(f));
          }
        }
      }
      return out;
    };
    const TapeEv::Kind kChannels[3] = {TapeEv::F64, TapeEv::Bit, TapeEv::Trip};
    auto channel_name = [](TapeEv::Kind c) -> const char* {
      return c == TapeEv::F64 ? "f64" : (c == TapeEv::Bit ? "bit" : "trip");
    };

    if (fwds.size() == 1 && bwds.size() == 1) {
      const Function& fwd = m.functions[fwds[0]];
      const Function& bwd = m.functions[bwds[0]];
      std::vector<TapeEv> all_pushes, all_pops;
      collect_pushes(collect_pushes, fwd.body, all_pushes);
      collect_pops(collect_pops, bwd.body, all_pops);
      for (TapeEv::Kind chan : kChannels) {
        const std::vector<TapeEv> pushes =
            filter_channel(filter_channel, all_pushes, chan);
        const std::vector<TapeEv> pops =
            filter_channel(filter_channel, all_pops, chan);
        const std::vector<TapeEv> expected =
            reverse_stream(reverse_stream, pushes);
        std::string why;
        if (!streams_equal(streams_equal, expected, pops, &why)) {
          return fail(std::string("Fwd/Bwd ") + channel_name(chan) + " " + why,
                      FuncId{bwds[0]}, bwd.body);
        }
      }
    }

    // Sequential symbolic-stack check for FwdBwd functions, run independently
    // per tape channel (F64, Bit, Trip): handles both forward-then-reverse
    // pairing and self-balanced loops/branches (e.g. reverse loops that push
    // and immediately pop their own kernel scratch).
    auto simulate_fwdbwd = [&](auto&& self, RegionId r, TapeEv::Kind chan,
                               std::vector<TapeEv>& stack,
                               std::string* why) -> bool {
      auto push_ev = [&](TapeEv ev) { append_ev(stack, std::move(ev)); };
      auto unpack_while_top = [&]() {
        // Mirror gen_while: Bwd(before_n) runs outside, then
        // For(n) { Bwd(after_i); Bwd(before_i); }.
        TapeEv top = std::move(stack.back());
        stack.pop_back();
        std::vector<TapeEv> rb = reverse_stream(reverse_stream, top.a);
        std::vector<TapeEv> ra = reverse_stream(reverse_stream, top.b);
        std::vector<TapeEv> loop_body;
        for (auto& e : ra) append_ev(loop_body, e);
        for (auto& e : reverse_stream(reverse_stream, top.a))
          append_ev(loop_body, e);
        if (!loop_body.empty())
          push_ev({TapeEv::For, 0, false, std::move(loop_body), {}, true});
        for (auto it = rb.rbegin(); it != rb.rend(); ++it)
          push_ev(std::move(*it));
      };
      auto pop_f64 = [&](int64_t n) -> bool {
        while (n > 0) {
          if (!stack.empty() && stack.back().kind == TapeEv::While) {
            unpack_while_top();
            continue;
          }
          if (stack.empty() || stack.back().kind != TapeEv::F64) {
            *why = "tape f64 underflow/mismatch (need " + std::to_string(n) +
                   ", stack=" + describe_stream(describe_stream, stack) + ")";
            return false;
          }
          if (stack.back().f64_len > n) {
            stack.back().f64_len -= n;
            return true;
          }
          n -= stack.back().f64_len;
          stack.pop_back();
        }
        return true;
      };
      auto pop_kind = [&](TapeEv::Kind k, const char* name) -> bool {
        if (stack.empty()) {
          *why = std::string("tape ") + name + " underflow (stack=[])";
          return false;
        }
        if (stack.back().kind == k) {
          stack.pop_back();
          return true;
        }
        // kIfPushBit lives on If; kLoopPushTrip lives on For/While.
        if (k == TapeEv::Bit && stack.back().kind == TapeEv::If &&
            stack.back().has_flag) {
          stack.back().has_flag = false;
          if (stack.back().a.empty() && stack.back().b.empty())
            stack.pop_back();
          return true;
        }
        if (k == TapeEv::Trip &&
            (stack.back().kind == TapeEv::For ||
             stack.back().kind == TapeEv::While) &&
            stack.back().has_flag) {
          if (stack.back().kind == TapeEv::While) {
            unpack_while_top();
          } else {
            TapeEv top = std::move(stack.back());
            stack.pop_back();
            top.has_flag = false;
            if (!top.a.empty()) push_ev(std::move(top));
          }
          return true;
        }
        *why = std::string("tape ") + name +
               " mismatch (stack=" + describe_stream(describe_stream, stack) +
               ")";
        return false;
      };
      auto region_net = [&](RegionId sub_r, std::vector<TapeEv>& pushes,
                            std::vector<TapeEv>& pops) -> bool {
        std::vector<TapeEv> inner;
        if (self(self, sub_r, chan, inner, why) && inner.empty()) return true;
        // Not self-balanced: fall back to push/pop streams for outer pairing.
        why->clear();
        std::vector<TapeEv> raw_p, raw_q;
        collect_pushes(collect_pushes, sub_r, raw_p);
        collect_pops(collect_pops, sub_r, raw_q);
        pushes = filter_channel(filter_channel, raw_p, chan);
        pops = filter_channel(filter_channel, raw_q, chan);
        return false;
      };
      for (OpId oi : m.regions[r.v].ops) {
        const Op op = m.op(oi);
        switch (op.kind) {
          case OpKind::TapePushF64:
            if (chan == TapeEv::F64)
              push_ev({TapeEv::F64, sum_operands(op, false), false, {}, {}});
            break;
          case OpKind::TapePushBit:
            if (chan == TapeEv::Bit) push_ev({TapeEv::Bit, 0, false, {}, {}});
            break;
          case OpKind::TapePushTrip:
            if (chan == TapeEv::Trip) push_ev({TapeEv::Trip, 0, false, {}, {}});
            break;
          case OpKind::Insert:
            if (chan == TapeEv::F64 && (op.law & kInsertSaveOld))
              push_ev({TapeEv::F64, insert_save_len(op), false, {}, {}});
            break;
          case OpKind::TapePopF64:
          case OpKind::TapeReadF64:
            if (chan == TapeEv::F64 && !pop_f64(sum_operands(op, true)))
              return false;
            break;
          case OpKind::TapePopBit:
          case OpKind::TapeReadBit:
            if (chan == TapeEv::Bit && !pop_kind(TapeEv::Bit, "bit"))
              return false;
            break;
          case OpKind::TapePopTrip:
          case OpKind::TapeReadTrip:
            if (chan == TapeEv::Trip && !pop_kind(TapeEv::Trip, "trip"))
              return false;
            break;
          case OpKind::CallKernel:
            if (chan != TapeEv::F64) break;
            if (op.sub ==
                    static_cast<uint16_t>(KernelCall::ForwardSaveScratch) &&
                op.aux < m.sites.size() && m.sites[op.aux].scratch_len > 0) {
              push_ev(
                  {TapeEv::F64, m.sites[op.aux].scratch_len, false, {}, {}});
            } else if (is_backward_kernel_call(op.sub) &&
                       op.aux < m.sites.size() &&
                       m.sites[op.aux].scratch_len > 0) {
              if (!pop_f64(m.sites[op.aux].scratch_len)) return false;
            }
            break;
          case OpKind::If: {
            const bool push_bit =
                (chan == TapeEv::Bit) && ((op.law & kIfPushBit) != 0);
            std::vector<TapeEv> tp, tq, ep, eq;
            const bool tb = region_net(op.region_id(0), tp, tq);
            const bool eb = region_net(op.region_id(1), ep, eq);
            if (!push_bit && tb && eb) break;
            if (push_bit || !tp.empty() || !ep.empty())
              push_ev({TapeEv::If, 0, push_bit, std::move(tp), std::move(ep)});
            if (!tq.empty() || !eq.empty()) {
              const std::vector<TapeEv> want{
                  {TapeEv::If, 0, false, std::move(tq), std::move(eq)}};
              if (stack.empty() || stack.back().kind != TapeEv::If) {
                *why = "tape If mismatch (stack=" +
                       describe_stream(describe_stream, stack) + ")";
                return false;
              }
              const std::vector<TapeEv> exp =
                  stack.back().pre_rev
                      ? std::vector<TapeEv>{stack.back()}
                      : reverse_stream(reverse_stream, {stack.back()});
              stack.pop_back();
              if (!streams_equal(streams_equal, exp, want, why)) return false;
            }
            break;
          }
          case OpKind::For: {
            const bool push_trip =
                (chan == TapeEv::Trip) && ((op.law & kLoopPushTrip) != 0);
            std::vector<TapeEv> bp, bq;
            const bool bal = region_net(op.region_id(0), bp, bq);
            if (!push_trip && bal) break;
            if (push_trip || !bp.empty())
              push_ev({TapeEv::For, 0, push_trip, std::move(bp), {}});
            if (!bq.empty()) {
              if (stack.empty() || (stack.back().kind != TapeEv::For &&
                                    stack.back().kind != TapeEv::While)) {
                *why = "tape For mismatch (stack=" +
                       describe_stream(describe_stream, stack) + ")";
                return false;
              }
              const TapeEv top = std::move(stack.back());
              stack.pop_back();
              const std::vector<TapeEv> exp =
                  top.pre_rev ? std::vector<TapeEv>{top}
                              : reverse_stream(reverse_stream, {top});
              // For a reversed While, Bwd(before_n) sits outside the For.
              const std::vector<TapeEv> want{
                  {TapeEv::For, 0, false, std::move(bq), {}}};
              if (!streams_equal(streams_equal, exp, want, why)) return false;
            }
            break;
          }
          case OpKind::While: {
            const bool push_trip =
                (chan == TapeEv::Trip) && ((op.law & kLoopPushTrip) != 0);
            std::vector<TapeEv> wbp, wbq, wap, waq;
            const bool bbal = region_net(op.region_id(0), wbp, wbq);
            const bool abal = region_net(op.region_id(1), wap, waq);
            if (!push_trip && bbal && abal) break;
            if (push_trip || !wbp.empty() || !wap.empty())
              push_ev({TapeEv::While, 0, push_trip, std::move(wbp),
                       std::move(wap)});
            if (!wbq.empty() || !waq.empty()) {
              *why = "unexpected tape pops inside While";
              return false;
            }
            break;
          }
          case OpKind::Const:
          case OpKind::Arg:
          case OpKind::Unary:
          case OpKind::Binary:
          case OpKind::Ternary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast:
          case OpKind::Extract:
          case OpKind::Gather:
          case OpKind::ScatterAdd:
          case OpKind::Broadcast:
          case OpKind::Reshape:
          case OpKind::Concat:
          case OpKind::Reduce:
          case OpKind::Yield:
          case OpKind::TargetAdd:
          case OpKind::Reject:
          case OpKind::FatalError:
          case OpKind::Print:
          case OpKind::Rng:
          case OpKind::AdjAccum:
          case OpKind::AdjZero:
          case OpKind::AdjRead:
          case OpKind::Copy:
          case OpKind::CheckIndex:
          case OpKind::DotRun:
          case OpKind::CustomVjp:
          case OpKind::Count_:
            break;
        }
      }
      return true;
    };

    for (uint32_t fi : fwdbwds) {
      const Function& fb = m.functions[fi];
      for (TapeEv::Kind chan : kChannels) {
        std::vector<TapeEv> stack;
        std::string why;
        if (!simulate_fwdbwd(simulate_fwdbwd, fb.body, chan, stack, &why)) {
          return fail(std::string("FwdBwd ") + channel_name(chan) + " " + why,
                      FuncId{fi}, fb.body);
        }
        if (!stack.empty()) {
          return fail(std::string("FwdBwd ") + channel_name(chan) +
                          " unpaired tape pushes remaining: " +
                          describe_stream(describe_stream, stack),
                      FuncId{fi}, fb.body);
        }
      }
    }
    return true;
  }

  // Independently checks Core-stage storage_of / val_offset bounds, disjoint
  // roots, backward liveness non-interference (F02), and sequential-vs-parallel
  // copy-group aliasing (F32).
  bool verify_storage_layout() {
    if (m.val_offset.empty() && m.storage_of.empty()) return true;
    const size_t nv = m.types.size();
    if (!m.storage_of.empty() && m.storage_of.size() != nv) {
      return fail("storage_of size (" + std::to_string(m.storage_of.size()) +
                  ") != types size (" + std::to_string(nv) + ")");
    }
    if (m.val_offset.size() != nv) {
      return fail("val_offset size (" + std::to_string(m.val_offset.size()) +
                  ") != types size (" + std::to_string(nv) + ")");
    }
    if (m.n_vals < 0) return fail("negative n_vals");

    std::vector<uint32_t> root(nv);
    for (size_t v = 0; v < nv; ++v) {
      if (m.storage_of.empty()) {
        root[v] = static_cast<uint32_t>(v);
        continue;
      }
      uint32_t cur = static_cast<uint32_t>(v);
      size_t steps = 0;
      while (cur < nv && m.storage_of[cur] != cur) {
        if (++steps > nv) {
          return fail("storage_of cycle involving ValueId " +
                      std::to_string(v));
        }
        cur = m.storage_of[cur];
      }
      if (cur >= nv) {
        return fail("storage_of[" + std::to_string(v) + "] out of range");
      }
      root[v] = cur;
    }

    struct SlotSpan {
      int64_t lo;
      int64_t hi;
      uint32_t v;
    };
    std::vector<int64_t> root_hi(nv, 0);
    std::vector<SlotSpan> roots;
    std::vector<SlotSpan> all_root_spans;
    roots.reserve(nv);
    for (size_t v = 0; v < nv; ++v) {
      const int64_t off = m.val_offset[v];
      const int64_t sz = m.types[v].size();
      if (off < 0 || sz < 0 || off > m.n_vals || sz > m.n_vals - off) {
        return fail("val_offset[" + std::to_string(v) + "] range [" +
                    std::to_string(off) + ", +" + std::to_string(sz) +
                    ") exceeds n_vals (" + std::to_string(m.n_vals) + ")");
      }
      if (m.val_offset[v] != m.val_offset[root[v]]) {
        return fail("val_offset[" + std::to_string(v) +
                    "] != val_offset[storage_root=" + std::to_string(root[v]) +
                    "]");
      }
      if (sz > 0) {
        const int64_t hi = off + sz;
        if (hi > root_hi[root[v]]) root_hi[root[v]] = hi;
        if (root[v] == v) roots.push_back({off, hi, static_cast<uint32_t>(v)});
      }
    }
    std::sort(roots.begin(), roots.end(),
              [](const SlotSpan& a, const SlotSpan& b) {
                return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
              });
    for (size_t i = 1; i < roots.size(); ++i) {
      if (roots[i - 1].hi > roots[i].lo) {
        return fail("distinct storage roots " + std::to_string(roots[i - 1].v) +
                    " and " + std::to_string(roots[i].v) +
                    " have overlapping slots");
      }
    }
    all_root_spans.reserve(nv);
    for (size_t r = 0; r < nv; ++r) {
      if (root_hi[r] > m.val_offset[r])
        all_root_spans.push_back(
            {m.val_offset[r], root_hi[r], static_cast<uint32_t>(r)});
    }
    std::sort(all_root_spans.begin(), all_root_spans.end(),
              [](const SlotSpan& a, const SlotSpan& b) {
                return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
              });
    bool all_root_spans_disjoint = true;
    for (size_t i = 1; i < all_root_spans.size(); ++i) {
      if (all_root_spans[i - 1].hi > all_root_spans[i].lo) {
        all_root_spans_disjoint = false;
        break;
      }
    }
    // CSR index of positive-size values sharing each storage root, sorted by
    // ValueId so conflict checks only inspect same-root candidates when all
    // root spans are disjoint (O(alias group size) instead of O(nv)).
    std::vector<uint32_t> root_head(nv + 1, 0);
    std::vector<uint32_t> root_members;
    if (all_root_spans_disjoint) {
      for (size_t v = 0; v < nv; ++v) {
        if (m.types[v].size() > 0) ++root_head[root[v] + 1];
      }
      for (size_t r = 0; r < nv; ++r) root_head[r + 1] += root_head[r];
      root_members.resize(root_head[nv]);
      std::vector<uint32_t> cur = root_head;
      for (size_t v = 0; v < nv; ++v) {
        if (m.types[v].size() > 0)
          root_members[cur[root[v]]++] = static_cast<uint32_t>(v);
      }
    }

    auto overlaps = [&](ValueId a, ValueId b) -> bool {
      const int64_t la = m.types[a.v].size();
      const int64_t lb = m.types[b.v].size();
      if (la <= 0 || lb <= 0) return false;
      return adj_offsets_overlap(m.val_offset[a.v], la, m.val_offset[b.v], lb);
    };
    auto check_copy_group = [&](FuncId fn_id, RegionId r, OpId oi,
                                const char* label, const ValueId* src,
                                const ValueId* dst, size_t n) -> bool {
      for (size_t j = 0; j < n; ++j) {
        if (m.val_offset[dst[j].v] == m.val_offset[src[j].v]) continue;
        for (size_t k = j + 1; k < n; ++k) {
          if (overlaps(dst[j], src[k])) {
            return fail(std::string(label) + " copy aliasing: dst[" +
                            std::to_string(j) + "] (ValueId " +
                            std::to_string(dst[j].v) + ") overlaps later src[" +
                            std::to_string(k) + "] (ValueId " +
                            std::to_string(src[k].v) + ")",
                        fn_id, r, oi);
          }
        }
      }
      return true;
    };

    const size_t nw = (nv + 63) / 64;
    using Bits = std::vector<uint64_t>;
    auto bit_set = [](Bits& b, uint32_t v) {
      b[v >> 6] |= (uint64_t{1} << (v & 63));
    };
    auto bit_clr = [](Bits& b, uint32_t v) {
      b[v >> 6] &= ~(uint64_t{1} << (v & 63));
    };
    auto bit_test = [](const Bits& b, uint32_t v) -> bool {
      return (b[v >> 6] & (uint64_t{1} << (v & 63))) != 0;
    };
    auto bit_or = [&](Bits& dst, const Bits& src) {
      bool changed = false;
      for (size_t i = 0; i < nw; ++i) {
        const uint64_t old = dst[i];
        dst[i] |= src[i];
        changed = changed || (dst[i] != old);
      }
      return changed;
    };
    auto for_each_bit = [&](const Bits& b, auto&& fn) -> bool {
      for (size_t w = 0; w < nw; ++w) {
        uint64_t x = b[w];
        while (x != 0) {
          const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(x));
          if (!fn(static_cast<uint32_t>((w << 6) + bit))) return false;
          x &= x - 1;
        }
      }
      return true;
    };

    // Values defined in non-Bwd functions and read at runtime by Bwd must stay
    // live across the whole defining function. Exclude values defined inside
    // Bwd itself so backward-local slots may be reused in forward functions.
    build_non_bwd_defs();
    Bits cross_fn_live(nw, 0);
    for (const Function& f : m.functions) {
      if (f.role != FunctionRole::Bwd) continue;
      std::vector<RegionId> stack{f.body};
      while (!stack.empty()) {
        const RegionId r = stack.back();
        stack.pop_back();
        for (OpId oi : m.regions[r.v].ops) {
          const Op op = m.op(oi);
          for (int k = 0; k < op.n_in; ++k) {
            const ValueId v = m.in(op, k);
            if (!is_cell_operand(op, k) &&
                !is_unused_primal_operand(m, op, k) && v.valid() &&
                v.v < non_bwd_defs.size() && non_bwd_defs[v.v])
              bit_set(cross_fn_live, v.v);
          }
          for (int k = 0; k < op.n_regions; ++k)
            stack.push_back(op.region_id(k));
        }
      }
    }

    auto check_def_vs_live = [&](FuncId fn_id, RegionId r, OpId oi,
                                 const Op* op, ValueId def,
                                 const Bits& live) -> bool {
      if (m.types[def.v].size() <= 0) return true;
      const int64_t def_off = m.val_offset[def.v];
      // CheckIndex intentionally shares storage with its input (identity
      // check, no mutation). Same-offset CheckIndex alias pairs are valid.
      const bool is_check_alias =
          op && op->kind == OpKind::CheckIndex && op->n_in == 1 &&
          op->n_out == 1 && m.val_offset[m.in(*op, 0).v] == def_off &&
          m.types[m.in(*op, 0).v].size() == m.types[def.v].size();
      auto check_live_candidate = [&](uint32_t lv) -> bool {
        if (lv == def.v) return true;
        if (is_check_alias && m.val_offset[lv] == def_off &&
            m.types[lv].size() == m.types[def.v].size()) {
          return true;
        }
        if (overlaps(def, ValueId{lv})) {
          return fail("storage liveness conflict: ValueId " +
                          std::to_string(def.v) + " overlaps live ValueId " +
                          std::to_string(lv),
                      fn_id, r, oi);
        }
        return true;
      };
      if (all_root_spans_disjoint) {
        const uint32_t rt = root[def.v];
        for (uint32_t idx = root_head[rt]; idx < root_head[rt + 1]; ++idx) {
          const uint32_t lv = root_members[idx];
          if (bit_test(live, lv) && !check_live_candidate(lv)) return false;
        }
        return true;
      }
      return for_each_bit(live, check_live_candidate);
    };

    // Single live bitset updated in place with a word-level undo trail so
    // If/For/While regions do O(dirty words) work without per-branch nw-word
    // heap allocations or memmoves (which hit ASan's large mmap allocator on
    // large models).
    struct WordSave {
      uint32_t w;
      uint64_t val;
    };
    Bits live(nw, 0);
    std::vector<WordSave> wtrail;
    std::vector<uint32_t> seen_wgen(nw, 0);
    std::vector<uint32_t> wpos(nw, UINT32_MAX);
    uint32_t cur_wgen = 0;

    auto set_bit = [&](uint32_t v) {
      const uint32_t w = v >> 6;
      const uint64_t mask = uint64_t{1} << (v & 63);
      if ((live[w] & mask) == 0) {
        wtrail.push_back({w, live[w]});
        live[w] |= mask;
      }
    };
    auto clr_bit = [&](uint32_t v) {
      const uint32_t w = v >> 6;
      const uint64_t mask = uint64_t{1} << (v & 63);
      if ((live[w] & mask) != 0) {
        wtrail.push_back({w, live[w]});
        live[w] &= ~mask;
      }
    };
    auto set_word = [&](uint32_t w, uint64_t val) {
      if (live[w] != val) {
        wtrail.push_back({w, live[w]});
        live[w] = val;
      }
    };
    auto rollback_w = [&](size_t mark) {
      while (wtrail.size() > mark) {
        const auto [w, old_v] = wtrail.back();
        wtrail.pop_back();
        live[w] = old_v;
      }
    };
    auto snap_and_rollback_w = [&](size_t mark) -> std::vector<WordSave> {
      std::vector<WordSave> out;
      if (wtrail.size() == mark) return out;
      if (++cur_wgen == 0) {
        std::fill(seen_wgen.begin(), seen_wgen.end(), 0);
        cur_wgen = 1;
      }
      out.reserve(wtrail.size() - mark);
      for (size_t i = mark; i < wtrail.size(); ++i) {
        const uint32_t w = wtrail[i].w;
        if (seen_wgen[w] != cur_wgen) {
          seen_wgen[w] = cur_wgen;
          out.push_back({w, live[w]});
        }
      }
      rollback_w(mark);
      return out;
    };
    auto apply_or_w = [&](const std::vector<WordSave>& delta) -> bool {
      bool changed = false;
      for (const auto [w, val] : delta) {
        const uint64_t next = live[w] | val;
        if (next != live[w]) {
          wtrail.push_back({w, live[w]});
          live[w] = next;
          changed = true;
        }
      }
      return changed;
    };
    auto merge_or_delta = [&](std::vector<WordSave>& dst,
                              const std::vector<WordSave>& src) -> bool {
      if (src.empty()) return false;
      for (uint32_t i = 0; i < static_cast<uint32_t>(dst.size()); ++i)
        wpos[dst[i].w] = i;
      bool changed = false;
      for (const auto [w, val] : src) {
        const uint32_t di = wpos[w];
        if (di != UINT32_MAX) {
          const uint64_t next = dst[di].val | val;
          if (next != dst[di].val) {
            dst[di].val = next;
            changed = true;
          }
        } else {
          const uint64_t next = live[w] | val;
          if (next != live[w]) {
            dst.push_back({w, next});
            changed = true;
          }
        }
      }
      for (const auto [w, val] : dst) wpos[w] = UINT32_MAX;
      return changed;
    };

    // Backward liveness pass checking interference & copy-group aliasing.
    auto walk_region = [&](auto&& self, FuncId fn_id, RegionId r,
                           bool check) -> bool {
      const Region& reg = m.regions[r.v];
      for (size_t pos = reg.ops.size(); pos-- > 0;) {
        const OpId oi = reg.ops[pos];
        const Op op = m.op(oi);
        if (check) {
          for (int k = 0; k < op.n_out; ++k) {
            if (!check_def_vs_live(fn_id, r, oi, &op, m.out(op, k), live))
              return false;
          }
        }
        if (op.kind == OpKind::If) {
          for (int k = 0; k < op.n_out; ++k) clr_bit(m.out(op, k).v);
          const size_t mark = wtrail.size();
          std::vector<WordSave> br_delta[2];
          for (int br = 0; br < 2; ++br) {
            const RegionId br_id = op.region_id(br);
            const Region& br_reg = m.regions[br_id.v];
            if (check && op.n_out > 0 && !br_reg.ops.empty()) {
              const Op y = m.op(br_reg.ops.back());
              if (y.kind == OpKind::Yield && y.n_in == op.n_out) {
                if (!check_copy_group(fn_id, br_id, br_reg.ops.back(), "If",
                                      &m.operands[y.first_in],
                                      &m.operands[op.first_out],
                                      static_cast<size_t>(op.n_out)))
                  return false;
              }
            }
            if (!self(self, fn_id, br_id, check)) return false;
            br_delta[br] = snap_and_rollback_w(mark);
          }
          // Merge br_delta[0] | br_delta[1] against live (branch_out).
          for (uint32_t i = 0; i < static_cast<uint32_t>(br_delta[0].size());
               ++i)
            wpos[br_delta[0][i].w] = i;
          for (const auto [w, e_val] : br_delta[1]) {
            const uint32_t ti = wpos[w];
            const uint64_t joined =
                (ti != UINT32_MAX ? br_delta[0][ti].val : live[w]) | e_val;
            if (ti != UINT32_MAX) wpos[w] = UINT32_MAX;
            set_word(w, joined);
          }
          for (const auto [w, t_val] : br_delta[0]) {
            if (wpos[w] != UINT32_MAX) {
              set_word(w, t_val | live[w]);
              wpos[w] = UINT32_MAX;
            }
          }
          set_bit(m.in(op, 0).v);
          continue;
        }
        if (op.kind == OpKind::For) {
          const RegionId body_id = op.region_id(0);
          const Region& body = m.regions[body_id.v];
          if ((op.law & kForReverse) != 0) {
            for (int iter = 0; iter < 8; ++iter) {
              const size_t mark = wtrail.size();
              if (!self(self, fn_id, body_id, false)) return false;
              std::vector<WordSave> delta = snap_and_rollback_w(mark);
              if (!apply_or_w(delta)) break;
            }
            if (check) {
              const size_t mark = wtrail.size();
              if (!self(self, fn_id, body_id, true)) return false;
              rollback_w(mark);
            }
            set_bit(m.in(op, 0).v);
            continue;
          }
          const size_t n_carry = static_cast<size_t>(op.n_out);
          if (check && n_carry > 0) {
            // For back-edge Yield runs as a parallel assignment in both the
            // interpreter (exec_yield(..., true)) and JIT
            // (copy_values_parallel), so only sequential init/exit copies are
            // checked for aliasing here.
            if (!check_copy_group(fn_id, r, oi, "For init",
                                  &m.operands[op.first_in + 2],
                                  body.args.data() + 1, n_carry) ||
                !check_copy_group(fn_id, r, oi, "For exit",
                                  body.args.data() + 1,
                                  &m.operands[op.first_out], n_carry))
              return false;
          }
          for (int k = 0; k < op.n_out; ++k) clr_bit(m.out(op, k).v);
          for (int iter = 0; iter < 8; ++iter) {
            const size_t mark = wtrail.size();
            if (!self(self, fn_id, body_id, false)) return false;
            for (ValueId a : body.args) clr_bit(a.v);
            std::vector<WordSave> delta = snap_and_rollback_w(mark);
            if (!apply_or_w(delta)) break;
          }
          if (check) {
            const size_t mark = wtrail.size();
            if (!self(self, fn_id, body_id, true)) return false;
            rollback_w(mark);
          }
          for (int k = 0; k < op.n_in; ++k) set_bit(m.in(op, k).v);
          continue;
        }
        if (op.kind == OpKind::While) {
          const RegionId rb_id = op.region_id(0);
          const RegionId ra_id = op.region_id(1);
          const Region& rb = m.regions[rb_id.v];
          const Region& ra = m.regions[ra_id.v];
          if (check) {
            if (op.n_in > 0 &&
                !check_copy_group(fn_id, r, oi, "While init",
                                  &m.operands[op.first_in], rb.args.data(),
                                  static_cast<size_t>(op.n_in)))
              return false;
            if (!rb.ops.empty()) {
              const Op yb = m.op(rb.ops.back());
              if (yb.kind == OpKind::Yield && yb.n_in == 1 + op.n_out &&
                  op.n_out > 0) {
                if (!check_copy_group(fn_id, rb_id, rb.ops.back(), "While exit",
                                      &m.operands[yb.first_in + 1],
                                      &m.operands[op.first_out],
                                      static_cast<size_t>(op.n_out)) ||
                    !check_copy_group(
                        fn_id, rb_id, rb.ops.back(), "While after-arg",
                        &m.operands[yb.first_in + 1], ra.args.data(),
                        static_cast<size_t>(op.n_out)))
                  return false;
              }
            }
            // While back-edge Yield runs as a parallel assignment in both the
            // interpreter (exec_yield(..., true)) and JIT
            // (copy_values_parallel), so only sequential init/exit/after-arg
            // copies are checked for aliasing here.
          }
          for (int k = 0; k < op.n_out; ++k) clr_bit(m.out(op, k).v);
          std::vector<WordSave> rb_delta, ra_delta;
          for (int iter = 0; iter < 8; ++iter) {
            const size_t ra_mark = wtrail.size();
            apply_or_w(ra_delta);
            if (!self(self, fn_id, ra_id, false)) return false;
            for (ValueId a : ra.args) clr_bit(a.v);
            std::vector<WordSave> to_rb = snap_and_rollback_w(ra_mark);

            const size_t rb_mark = wtrail.size();
            apply_or_w(rb_delta);
            if (!self(self, fn_id, rb_id, false)) return false;
            for (ValueId a : rb.args) clr_bit(a.v);
            std::vector<WordSave> to_ra = snap_and_rollback_w(rb_mark);

            const bool c1 = merge_or_delta(rb_delta, to_rb);
            const bool c2 = merge_or_delta(ra_delta, to_ra);
            if (!c1 && !c2) break;
          }
          if (check) {
            const size_t ra_mark = wtrail.size();
            apply_or_w(ra_delta);
            if (!self(self, fn_id, ra_id, true)) return false;
            rollback_w(ra_mark);

            const size_t rb_mark = wtrail.size();
            apply_or_w(rb_delta);
            if (!self(self, fn_id, rb_id, true)) return false;
            rollback_w(rb_mark);
          }
          apply_or_w(rb_delta);
          for (int k = 0; k < op.n_in; ++k) set_bit(m.in(op, k).v);
          continue;
        }
        for (int k = 0; k < op.n_out; ++k) clr_bit(m.out(op, k).v);
        for (int k = 0; k < op.n_in; ++k) {
          if (!is_cell_operand(op, k) && !is_unused_primal_operand(m, op, k))
            set_bit(m.in(op, k).v);
        }
      }
      if (check) {
        for (ValueId a : reg.args) {
          if (!check_def_vs_live(fn_id, r, {}, nullptr, a, live)) return false;
        }
      }
      for (ValueId a : reg.args) clr_bit(a.v);
      return true;
    };

    for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size());
         ++fi) {
      const Function& f = m.functions[fi];
      std::fill(live.begin(), live.end(), 0);
      wtrail.clear();
      for (ValueId res : f.results) bit_set(live, res.v);
      if (f.role != FunctionRole::Bwd) bit_or(live, cross_fn_live);
      if (!walk_region(walk_region, FuncId{fi}, f.body, true)) return false;
    }
    return true;
  }
  // (via whole-cell AdjZero, kAdjZeroPrefix, AdjAccum.Assign, or kAdjOverwrite)
  // on every control-flow path before any read (including implicit compensation
  // cell reads) or accumulating write, and that every parameter cell is
  // initialized before function exit.
  bool verify_adj_definite_init(FuncId fn_id, const Function& f) {
    const uint32_t nc = f.n_adj_cells;
    const std::vector<int64_t>& cell_len = cur_cell_len;
    std::vector<uint8_t> init(nc, 0);
    for (uint32_t c = 0; c < nc; ++c) {
      if (f.adj_cell_offset[c] + cell_len[c] <= f.n_adj_entry) init[c] = 1;
    }

    auto cell_of = [&](ValueId v) -> uint32_t {
      if (!has_adj_cell(f, v)) return kNone;
      return f.val_to_adj_cell[v.v];
    };

    struct RangeInit {
      ValueId lo{};
      ValueId hi{};
      ValueId lse_vec{};
      bool valid = false;
      bool lse_popped = false;
    };
    std::vector<RangeInit> range_init_root(nc);
    std::vector<OpId> def_op(m.types.size());
    {
      auto index_defs = [&](auto&& self, RegionId r) -> void {
        for (OpId oi : m.regions[r.v].ops) {
          const Op op = m.op(oi);
          for (int k = 0; k < op.n_out; ++k) {
            const ValueId ov = m.out(op, k);
            if (ov.v < def_op.size()) def_op[ov.v] = oi;
          }
          for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
        }
      };
      index_defs(index_defs, f.body);
    }
    auto const_scalar = [&](ValueId v, double* out) -> bool {
      if (!v.valid() || v.v >= m.types.size() || m.types[v.v].size() != 1)
        return false;
      const OpId oi = def_op[v.v];
      if (!oi.valid()) return false;
      const Op op = m.op(oi);
      if (op.kind != OpKind::Const || op.n_out != 1 || op.aux >= m.pool.size())
        return false;
      *out = m.pool[op.aux];
      return true;
    };
    auto is_matching_ranged_lse = [&](const Op& op, uint32_t c,
                                      const RangeInit& ri) -> bool {
      if (!ri.valid || op.kind != OpKind::CallKernel ||
          (op.sub != static_cast<uint16_t>(KernelCall::BackwardPop) &&
           op.sub != static_cast<uint16_t>(KernelCall::BackwardRead)) ||
          (op.flags & kCompensated) != 0 || op.law != 3 || op.n_in < 6 ||
          op.aux >= m.sites.size() ||
          m.sites[op.aux].opcode != OP_LOG_SUM_EXP) {
        return false;
      }
      return cell_of(m.in(op, 0)) == c && cell_of(m.in(op, 1)) != c &&
             cell_of(m.in(op, 2)) != c && m.in(op, 4).v == ri.lo.v &&
             m.in(op, 5).v == ri.hi.v;
    };
    auto strip_check = [&](ValueId v) -> ValueId {
      for (int step = 0; step < 4 && v.valid() && v.v < def_op.size(); ++step) {
        const OpId oi = def_op[v.v];
        if (!oi.valid()) break;
        const Op d = m.op(oi);
        if (d.kind == OpKind::CheckIndex && d.n_in == 1)
          v = m.in(d, 0);
        else
          break;
      }
      return v;
    };
    auto is_int_offset = [&](ValueId v, ValueId base, double delta) -> bool {
      v = strip_check(v);
      if (!v.valid() || v.v >= def_op.size() || !def_op[v.v].valid())
        return false;
      const Op d = m.op(def_op[v.v]);
      if (d.kind != OpKind::Binary || d.n_in != 2) return false;
      double cval = 0.0;
      if (static_cast<BinaryOp>(d.sub) == BinaryOp::IAdd) {
        return (strip_check(m.in(d, 0)).v == base.v &&
                const_scalar(m.in(d, 1), &cval) && cval == delta) ||
               (strip_check(m.in(d, 1)).v == base.v &&
                const_scalar(m.in(d, 0), &cval) && cval == delta);
      }
      if (static_cast<BinaryOp>(d.sub) == BinaryOp::ISub) {
        return strip_check(m.in(d, 0)).v == base.v &&
               const_scalar(m.in(d, 1), &cval) && cval == -delta;
      }
      return false;
    };
    auto is_bound_from_const = [&](ValueId v, double want) -> bool {
      double x = 0.0;
      if (const_scalar(v, &x) && x == want) return true;
      if (!v.valid() || v.v >= def_op.size() || !def_op[v.v].valid())
        return false;
      const Op d = m.op(def_op[v.v]);
      if (d.kind == OpKind::Cast &&
          static_cast<CastOp>(d.sub) == CastOp::ToF64 && d.n_in == 1) {
        v = m.in(d, 0);
        if (const_scalar(v, &x) && x == want) return true;
        if (!v.valid() || v.v >= def_op.size() || !def_op[v.v].valid())
          return false;
      }
      const Op d2 = m.op(def_op[v.v]);
      if (d2.kind != OpKind::If || d2.n_regions != 2) return false;
      int slot = -1;
      for (int k = 0; k < d2.n_out; ++k)
        if (m.out(d2, k).v == v.v) slot = k;
      if (slot < 0) return false;
      for (int arm = 0; arm < 2; ++arm) {
        const auto& ops = m.regions[d2.region_id(arm).v].ops;
        if (ops.empty()) return false;
        const Op yop = m.op(ops.back());
        if (yop.kind != OpKind::Yield || slot >= yop.n_in ||
            !const_scalar(m.in(yop, slot), &x) || x != want)
          return false;
      }
      return true;
    };
    auto is_bound_from_k = [&](ValueId v, ValueId k_out) -> bool {
      if (strip_check(v).v == k_out.v) return true;
      if (!v.valid() || v.v >= def_op.size() || !def_op[v.v].valid())
        return false;
      const Op d = m.op(def_op[v.v]);
      if (d.kind == OpKind::Cast &&
          static_cast<CastOp>(d.sub) == CastOp::ToF64 && d.n_in == 1) {
        v = m.in(d, 0);
        if (strip_check(v).v == k_out.v) return true;
        if (!v.valid() || v.v >= def_op.size() || !def_op[v.v].valid())
          return false;
      }
      const Op d2 = m.op(def_op[v.v]);
      if (d2.kind != OpKind::If || d2.n_regions != 2) return false;
      int slot = -1;
      for (int k = 0; k < d2.n_out; ++k)
        if (m.out(d2, k).v == v.v) slot = k;
      if (slot < 0) return false;
      for (int arm = 0; arm < 2; ++arm) {
        const auto& ops = m.regions[d2.region_id(arm).v].ops;
        if (ops.empty()) return false;
        const Op yop = m.op(ops.back());
        if (yop.kind != OpKind::Yield || slot >= yop.n_in ||
            strip_check(m.in(yop, slot)).v != k_out.v)
          return false;
      }
      return true;
    };
    // Dynamic InsertPull on a RangeInit cell is only allowed when it matches
    // the proven sequential-Insert + While -> OP_LOG_SUM_EXP(1, k_out) pattern:
    // - ri.lo and ri.hi are outputs of a TapePopF64/TapeReadF64 op (matching
    //   the BackwardPop(OP_LOG_SUM_EXP) on ri.lse_vec);
    // - ri.lse_vec is output 1 of a While starting at const K >= 2 (fed by
    //   chain[0..K-1] Inserts) with body step k_next = k + 1 and Insert at
    //   k_next - 1, feeding a Forward/ForwardSaveScratch OP_LOG_SUM_EXP(1,
    //   k_out);
    // - InsertPull reads src = one of those Inserts at its matching index.
    auto is_proven_dynamic_range_pull = [&](const Op& op, uint32_t c,
                                            const RangeInit& ri) -> bool {
      if (!ri.valid || !ri.lse_popped || !ri.lse_vec.valid() ||
          ri.lse_vec.v >= def_op.size() || !def_op[ri.lse_vec.v].valid())
        return false;
      if (!ri.lo.valid() || !ri.hi.valid() || ri.lo.v >= def_op.size() ||
          ri.hi.v >= def_op.size() || !def_op[ri.lo.v].valid() ||
          !def_op[ri.hi.v].valid())
        return false;
      const Op lo_op = m.op(def_op[ri.lo.v]);
      const Op hi_op = m.op(def_op[ri.hi.v]);
      if ((lo_op.kind != OpKind::TapePopF64 &&
           lo_op.kind != OpKind::TapeReadF64) ||
          (hi_op.kind != OpKind::TapePopF64 &&
           hi_op.kind != OpKind::TapeReadF64) ||
          def_op[ri.lo.v].v != def_op[ri.hi.v].v)
        return false;
      const Op wop = m.op(def_op[ri.lse_vec.v]);
      if (wop.kind != OpKind::While || wop.n_in != 3 || wop.n_out != 3 ||
          wop.n_regions != 2 || m.out(wop, 1).v != ri.lse_vec.v)
        return false;
      double k_init_v = 0.0;
      if (!const_scalar(m.in(wop, 0), &k_init_v) || k_init_v < 2.0 ||
          k_init_v > 16.0 || k_init_v != std::floor(k_init_v))
        return false;
      const int64_t k_init = static_cast<int64_t>(k_init_v);
      const ValueId k_out = m.out(wop, 0);
      // Verify ri.lse_vec feeds a Forward/ForwardSaveScratch OP_LOG_SUM_EXP
      // with bounds (1.0, k_out).
      bool saw_fwd_lse = false;
      auto find_fwd_lse = [&](auto&& self, RegionId cr) -> void {
        if (saw_fwd_lse) return;
        for (OpId oi : m.regions[cr.v].ops) {
          const Op q = m.op(oi);
          if (q.kind == OpKind::CallKernel &&
              (q.sub == static_cast<uint16_t>(KernelCall::Forward) ||
               q.sub ==
                   static_cast<uint16_t>(KernelCall::ForwardSaveScratch)) &&
              q.n_in == 3 && q.aux < m.sites.size() &&
              m.sites[q.aux].opcode == OP_LOG_SUM_EXP &&
              m.in(q, 0).v == ri.lse_vec.v &&
              is_bound_from_const(m.in(q, 1), 1.0) &&
              is_bound_from_k(m.in(q, 2), k_out)) {
            saw_fwd_lse = true;
            return;
          }
          for (int k = 0; k < q.n_regions; ++k) self(self, q.region_id(k));
        }
      };
      find_fwd_lse(find_fwd_lse, f.body);
      if (!saw_fwd_lse) return false;
      // Walk the pre-loop Insert chain backwards from wop.in(1).
      const ValueId src = m.in(op, 1);
      const ValueId idx = m.in(op, 2);
      ValueId cur = m.in(wop, 1);
      for (int64_t t = k_init - 1; t >= 0; --t) {
        if (!cur.valid() || cur.v >= def_op.size() || !def_op[cur.v].valid())
          return false;
        const Op ins = m.op(def_op[cur.v]);
        if (ins.kind != OpKind::Insert || ins.n_in != 3 || ins.n_out != 1 ||
            (ins.law & (kInsertRun | kInsertSaveOld)) != 0 || cell_of(cur) != c)
          return false;
        double ins_idx = 0.0;
        if (!const_scalar(m.in(ins, 1), &ins_idx) ||
            ins_idx != static_cast<double>(t))
          return false;
        if (cur.v == src.v) {
          double pull_idx = 0.0;
          return const_scalar(idx, &pull_idx) && pull_idx == ins_idx;
        }
        cur = m.in(ins, 0);
      }
      // Otherwise src must be the While body's conditional Insert at k_next-1.
      const RegionId body_r = wop.region_id(1);
      if (m.regions[body_r.v].args.size() != 3 ||
          m.regions[body_r.v].ops.empty())
        return false;
      const Op by = m.op(m.regions[body_r.v].ops.back());
      if (by.kind != OpKind::Yield || by.n_in != 3) return false;
      const ValueId k_b = m.regions[body_r.v].args[0];
      const ValueId k_next = m.in(by, 0), vec_next = m.in(by, 1);
      if (!is_int_offset(k_next, k_b, 1.0) || !vec_next.valid() ||
          vec_next.v >= def_op.size() || !def_op[vec_next.v].valid())
        return false;
      const Op if_op = m.op(def_op[vec_next.v]);
      if (if_op.kind != OpKind::If || if_op.n_regions != 2 || if_op.n_out != 2)
        return false;
      const auto& then_ops = m.regions[if_op.region_id(0).v].ops;
      if (then_ops.empty()) return false;
      const Op ty = m.op(then_ops.back());
      if (ty.kind != OpKind::Yield || ty.n_in != 2) return false;
      const ValueId ins_v = m.in(ty, 0);
      if (src.v != ins_v.v || !ins_v.valid() || ins_v.v >= def_op.size() ||
          !def_op[ins_v.v].valid())
        return false;
      const Op ins = m.op(def_op[ins_v.v]);
      if (ins.kind != OpKind::Insert || ins.n_in != 3 ||
          (ins.law & (kInsertRun | kInsertSaveOld)) != 0 ||
          !is_int_offset(m.in(ins, 1), k_next, -1.0))
        return false;
      // Match pull index: ISub(IAdd(k_prev, 1), 1) where k_prev is a While
      // backward-loop counter arg or non-const scalar derived from the pop.
      const ValueId sidx = strip_check(idx);
      if (!sidx.valid() || sidx.v >= def_op.size() || !def_op[sidx.v].valid())
        return false;
      const Op sd = m.op(def_op[sidx.v]);
      double one = 0.0;
      if (sd.kind != OpKind::Binary ||
          static_cast<BinaryOp>(sd.sub) != BinaryOp::ISub || sd.n_in != 2 ||
          !const_scalar(m.in(sd, 1), &one) || one != 1.0)
        return false;
      const ValueId inner = strip_check(m.in(sd, 0));
      if (!inner.valid() || inner.v >= def_op.size() ||
          !def_op[inner.v].valid())
        return false;
      const Op id_op = m.op(def_op[inner.v]);
      return id_op.kind == OpKind::Binary &&
             static_cast<BinaryOp>(id_op.sub) == BinaryOp::IAdd &&
             id_op.n_in == 2 && const_scalar(m.in(id_op, 1), &one) &&
             one == 1.0;
    };

    auto range_eq = [](const RangeInit& a, const RangeInit& b) -> bool {
      return a.valid == b.valid && a.lse_popped == b.lse_popped &&
             a.lo.v == b.lo.v && a.hi.v == b.hi.v && a.lse_vec.v == b.lse_vec.v;
    };
    struct SavedCell {
      uint32_t c;
      uint8_t init;
      RangeInit range;
    };
    // Sorted cell indices for O(log nc + |hits|) prefix and range AdjZero
    // updates instead of scanning all nc cells per op.
    std::vector<uint32_t> cells_by_lo(nc);
    std::vector<uint32_t> cells_by_hi(nc);
    for (uint32_t c = 0; c < nc; ++c) {
      cells_by_lo[c] = c;
      cells_by_hi[c] = c;
    }
    std::sort(cells_by_lo.begin(), cells_by_lo.end(),
              [&](uint32_t a, uint32_t b) {
                return f.adj_cell_offset[a] < f.adj_cell_offset[b];
              });
    std::sort(cells_by_hi.begin(), cells_by_hi.end(),
              [&](uint32_t a, uint32_t b) {
                return f.adj_cell_offset[a] + cell_len[a] <
                       f.adj_cell_offset[b] + cell_len[b];
              });

    // Undo trails avoid O(nc) copies and merges on every If/For/While region.
    std::vector<uint8_t>& cur = init;
    std::vector<RangeInit>& rinit = range_init_root;
    std::vector<std::pair<uint32_t, uint8_t>> init_trail;
    std::vector<std::pair<uint32_t, RangeInit>> range_trail;
    std::vector<uint32_t> seen_gen(nc, 0);
    std::vector<uint32_t> t_pos(nc, UINT32_MAX);
    uint32_t cur_gen = 0;

    auto set_init = [&](uint32_t c, uint8_t val) {
      if (cur[c] != val) {
        init_trail.push_back({c, cur[c]});
        cur[c] = val;
      }
    };
    auto set_range = [&](uint32_t c, const RangeInit& val) {
      if (!range_eq(rinit[c], val)) {
        range_trail.push_back({c, rinit[c]});
        rinit[c] = val;
      }
    };
    auto rollback = [&](size_t im, size_t rm) {
      while (init_trail.size() > im) {
        const auto [c, old_v] = init_trail.back();
        init_trail.pop_back();
        cur[c] = old_v;
      }
      while (range_trail.size() > rm) {
        const auto [c, old_r] = range_trail.back();
        range_trail.pop_back();
        rinit[c] = old_r;
      }
    };
    auto snapshot_and_rollback = [&](size_t im,
                                     size_t rm) -> std::vector<SavedCell> {
      std::vector<SavedCell> saved;
      if (init_trail.size() == im && range_trail.size() == rm) return saved;
      if (++cur_gen == 0) {
        std::fill(seen_gen.begin(), seen_gen.end(), 0);
        cur_gen = 1;
      }
      saved.reserve((init_trail.size() - im) + (range_trail.size() - rm));
      for (size_t i = im; i < init_trail.size(); ++i) {
        const uint32_t c = init_trail[i].first;
        if (seen_gen[c] != cur_gen) {
          seen_gen[c] = cur_gen;
          saved.push_back({c, cur[c], rinit[c]});
        }
      }
      for (size_t i = rm; i < range_trail.size(); ++i) {
        const uint32_t c = range_trail[i].first;
        if (seen_gen[c] != cur_gen) {
          seen_gen[c] = cur_gen;
          saved.push_back({c, cur[c], rinit[c]});
        }
      }
      rollback(im, rm);
      return saved;
    };
    auto merge_cell = [&](uint32_t c, uint8_t t_i, const RangeInit& t_r,
                          uint8_t e_i, const RangeInit& e_r) {
      const uint8_t joined = t_i & e_i;
      set_init(c, joined);
      if (joined) {
        set_range(c, {});
      } else if (t_r.valid && e_r.valid && t_r.lo.v == e_r.lo.v &&
                 t_r.hi.v == e_r.hi.v) {
        set_range(c,
                  {t_r.lo, t_r.hi,
                   (t_r.lse_vec.v == e_r.lse_vec.v) ? t_r.lse_vec : ValueId{},
                   true, t_r.lse_popped && e_r.lse_popped});
      } else if (t_i && e_r.valid) {
        set_range(c, e_r);
      } else if (e_i && t_r.valid) {
        set_range(c, t_r);
      } else {
        set_range(c, {});
      }
    };
    auto mark_range_init = [&](int64_t lo, int64_t hi) {
      auto it = std::lower_bound(cells_by_lo.begin(), cells_by_lo.end(), lo,
                                 [&](uint32_t c, int64_t target) {
                                   return f.adj_cell_offset[c] < target;
                                 });
      for (; it != cells_by_lo.end() && f.adj_cell_offset[*it] <= hi; ++it) {
        const uint32_t c = *it;
        if (f.adj_cell_offset[c] + cell_len[c] <= hi) {
          set_init(c, 1);
          set_range(c, {});
        }
      }
    };

    auto check_region = [&](auto&& self, RegionId r, bool& reachable) -> bool {
      for (OpId oi : m.regions[r.v].ops) {
        if (!reachable) break;
        const Op op = m.op(oi);
        if (op.kind == OpKind::Reject || op.kind == OpKind::FatalError) {
          reachable = false;
          break;
        }
        if (op.kind == OpKind::If) {
          const size_t im = init_trail.size();
          const size_t rm = range_trail.size();
          bool t_reach = true, e_reach = true;
          if (!self(self, op.region_id(0), t_reach)) return false;
          std::vector<SavedCell> t_saved = snapshot_and_rollback(im, rm);
          if (!self(self, op.region_id(1), e_reach)) return false;
          std::vector<SavedCell> e_saved = snapshot_and_rollback(im, rm);
          if (t_reach && e_reach) {
            for (uint32_t i = 0; i < static_cast<uint32_t>(t_saved.size()); ++i)
              t_pos[t_saved[i].c] = i;
            for (const SavedCell& e : e_saved) {
              const uint32_t ti = t_pos[e.c];
              if (ti != UINT32_MAX) {
                merge_cell(e.c, t_saved[ti].init, t_saved[ti].range, e.init,
                           e.range);
                t_pos[e.c] = UINT32_MAX;
              } else {
                merge_cell(e.c, cur[e.c], rinit[e.c], e.init, e.range);
              }
            }
            for (const SavedCell& t : t_saved) {
              if (t_pos[t.c] != UINT32_MAX) {
                merge_cell(t.c, t.init, t.range, cur[t.c], rinit[t.c]);
                t_pos[t.c] = UINT32_MAX;
              }
            }
          } else if (t_reach) {
            for (const SavedCell& t : t_saved) {
              set_init(t.c, t.init);
              set_range(t.c, t.range);
            }
          } else if (e_reach) {
            for (const SavedCell& e : e_saved) {
              set_init(e.c, e.init);
              set_range(e.c, e.range);
            }
          } else {
            reachable = false;
          }
          continue;
        }
        if (op.kind == OpKind::For || op.kind == OpKind::While) {
          for (int k = 0; k < op.n_regions; ++k) {
            const size_t im = init_trail.size();
            const size_t rm = range_trail.size();
            bool loop_reach = true;
            if (!self(self, op.region_id(k), loop_reach)) return false;
            rollback(im, rm);
          }
          continue;
        }

        const AdjOpEffects eff = decode_adj_op_effects(m, f, cell_len, op);

        // Check all adjoint reads first (including implicit compensation-cell
        // reads for kCompensated ops).
        for (uint32_t c : eff.reads) {
          if (!cur[c]) {
            bool allowed = false;
            if (op.kind == OpKind::AdjAccum &&
                static_cast<AdjMode>(op.sub) == AdjMode::InsertPull &&
                op.n_in == 3 && (op.flags & kCompensated) == 0 &&
                cell_of(m.in(op, 1)) == c && cell_of(m.in(op, 0)) != c &&
                rinit[c].valid && rinit[c].lse_popped) {
              const ValueId dst_v = m.in(op, 0);
              const ValueId idx_v_id = m.in(op, 2);
              const bool is_run = (op.law & kInsertRun) != 0;
              const int64_t len =
                  (dst_v.v < m.types.size()) ? m.types[dst_v.v].size() : 0;
              if (idx_v_id.v < m.types.size() &&
                  m.types[idx_v_id.v].size() == 1 && len >= 1 &&
                  (is_run || len == 1)) {
                double lo_v = 0.0, hi_v = 0.0, idx_v = 0.0;
                if (const_scalar(rinit[c].lo, &lo_v) &&
                    const_scalar(rinit[c].hi, &hi_v) &&
                    const_scalar(idx_v_id, &idx_v)) {
                  allowed = std::isfinite(lo_v) && std::isfinite(hi_v) &&
                            std::isfinite(idx_v) && lo_v <= hi_v &&
                            idx_v >= lo_v - 1.0 &&
                            idx_v + static_cast<double>(len) <= hi_v;
                } else if (!is_run) {
                  allowed = is_proven_dynamic_range_pull(op, c, rinit[c]);
                }
              }
            }
            if (allowed) continue;
            if ((op.flags & kCompensated) != 0) {
              for (const AdjOpEffects::Write& w : eff.writes) {
                if (w.cell < f.comp_cell.size() && f.comp_cell[w.cell] == c) {
                  return fail(
                      "kCompensated op reads uninitialized compensation cell " +
                          std::to_string(c),
                      fn_id, r, oi);
                }
              }
            }
            return fail(
                "op reads uninitialized adjoint cell " + std::to_string(c),
                fn_id, r, oi);
          }
        }

        if (op.kind == OpKind::AdjZero) {
          if (eff.prefix_zero_len >= 0) {
            for (uint32_t c : cells_by_hi) {
              if (f.adj_cell_offset[c] + cell_len[c] > eff.prefix_zero_len)
                break;
              set_init(c, 1);
              set_range(c, {});
            }
          } else if ((op.law & kAdjZeroRange) != 0) {
            // Partial range zero does not establish whole-cell initialization;
            // track the exact bound pair so only matching ranged LSE backward
            // pops (and subsequent InsertPull reads) may touch this cell.
            for (const AdjOpEffects::Write& w : eff.writes) {
              if (!cur[w.cell])
                set_range(w.cell,
                          {m.in(op, 1), m.in(op, 2), ValueId{}, true, false});
            }
          } else if (eff.unconditional_overwrite && eff.can_overwrite) {
            for (const AdjOpEffects::Write& w : eff.writes) {
              const int64_t lo = f.adj_cell_offset[w.cell];
              mark_range_init(lo, lo + cell_len[w.cell]);
            }
          }
          continue;
        }

        if (!eff.writes.empty()) {
          const bool ow =
              eff.unconditional_overwrite || (op.flags & kAdjOverwrite) != 0;
          if (ow) {
            if (!eff.can_overwrite) {
              return fail(
                  "kAdjOverwrite/Assign does not cover full adjoint cell",
                  fn_id, r, oi);
            }
            for (const AdjOpEffects::Write& w : eff.writes) {
              const int64_t lo = f.adj_cell_offset[w.cell];
              mark_range_init(lo, lo + cell_len[w.cell]);
            }
          } else {
            for (const AdjOpEffects::Write& w : eff.writes) {
              if (!cur[w.cell]) {
                if (is_matching_ranged_lse(op, w.cell, rinit[w.cell])) {
                  RangeInit next = rinit[w.cell];
                  next.lse_popped = true;
                  next.lse_vec = m.in(op, 0);
                  set_range(w.cell, next);
                  continue;
                }
                return fail("op accumulates into uninitialized adjoint cell " +
                                std::to_string(w.cell),
                            fn_id, r, oi);
              }
            }
          }
        }
      }
      return true;
    };

    bool reachable = true;
    if (!check_region(check_region, f.body, reachable)) return false;
    if (reachable) {
      for (ValueId p : f.params) {
        const uint32_t c = cell_of(p);
        if (c != kNone && !init[c]) {
          return fail("parameter adjoint cell " + std::to_string(c) +
                          " may be uninitialized at function exit",
                      fn_id, f.body);
        }
      }
    }
    return true;
  }

  // Verifies Part 2C contract: any value defined by an op stamped with
  // OpFlags::kRequiresCompensatedAdjoint whose adjoint cell receives loop
  // updates in a Bwd function must receive compensated adjoint accumulation.
  bool verify_compensated_adjoint_contract() {
    std::vector<ValueId> required_vals;
    std::vector<uint8_t> seen_reg(m.regions.size(), 0);
    std::vector<RegionId> stack;
    for (const Function& f : m.functions) {
      if (f.role == FunctionRole::Bwd) continue;
      if (f.body.valid() && f.body.v < m.regions.size())
        stack.push_back(f.body);
    }
    while (!stack.empty()) {
      const RegionId r = stack.back();
      stack.pop_back();
      if (seen_reg[r.v]) continue;
      seen_reg[r.v] = 1;
      for (OpId oi : m.regions[r.v].ops) {
        const Op op = m.op(oi);
        if ((op.flags & kRequiresCompensatedAdjoint) != 0) {
          for (int k = 0; k < op.n_out; ++k)
            required_vals.push_back(m.out(op, k));
        }
        for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      }
    }
    if (required_vals.empty()) return true;

    for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size());
         ++fi) {
      const Function& bwd = m.functions[fi];
      if (bwd.role != FunctionRole::Bwd && bwd.role != FunctionRole::FwdBwd)
        continue;
      std::unordered_set<uint32_t> req_cells;
      for (ValueId v : required_vals) {
        if (has_adj_cell(bwd, v)) req_cells.insert(bwd.val_to_adj_cell[v.v]);
      }
      if (req_cells.empty()) continue;

      struct CellUpdate {
        bool has_compensated = false;
        OpId uncomp_op;
        RegionId uncomp_reg;
      };
      std::unordered_map<uint32_t, CellUpdate> updates;
      const std::vector<int64_t> bwd_cell_len =
          compute_adj_cell_lengths(m, bwd);

      std::unordered_map<uint32_t, int> cell_zero_depth;
      auto record_reset =
          [&](uint32_t c, int depth,
              std::vector<std::pair<uint32_t, std::optional<int>>>&
                  saved_zero) {
            if (!req_cells.count(c)) return;
            auto it = cell_zero_depth.find(c);
            saved_zero.push_back({c, it != cell_zero_depth.end()
                                         ? std::optional<int>(it->second)
                                         : std::nullopt});
            cell_zero_depth[c] = depth;
          };
      auto walk_bwd = [&](auto&& self, RegionId r, int loop_depth) -> void {
        std::vector<std::pair<uint32_t, std::optional<int>>> saved_zero;
        for (OpId oi : m.regions[r.v].ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::AdjZero) {
            const AdjOpEffects eff =
                decode_adj_op_effects(m, bwd, bwd_cell_len, op);
            if (eff.prefix_zero_len >= 0) {
              for (uint32_t c = 0; c < bwd.n_adj_cells; ++c) {
                if (bwd.adj_cell_offset[c] + bwd_cell_len[c] <=
                    eff.prefix_zero_len) {
                  record_reset(c, loop_depth, saved_zero);
                }
              }
            } else if (eff.can_overwrite && eff.unconditional_overwrite) {
              for (const AdjOpEffects::Write& w : eff.writes)
                record_reset(w.cell, loop_depth, saved_zero);
            }
          } else if (op.kind == OpKind::AdjAccum ||
                     (op.kind == OpKind::CallKernel &&
                      is_backward_kernel_call(op.sub))) {
            const AdjOpEffects eff =
                decode_adj_op_effects(m, bwd, bwd_cell_len, op);
            const bool full_ow =
                eff.can_overwrite && (eff.unconditional_overwrite ||
                                      (op.flags & kAdjOverwrite) != 0);
            if (full_ow) {
              for (const AdjOpEffects::Write& w : eff.writes)
                record_reset(w.cell, loop_depth, saved_zero);
            }
          }
          if (loop_depth > 0) {
            auto note = [&](ValueId target) {
              if (!has_adj_cell(bwd, target)) return;
              const uint32_t c = bwd.val_to_adj_cell[target.v];
              if (!req_cells.count(c)) return;
              auto zit = cell_zero_depth.find(c);
              const int zdepth = zit != cell_zero_depth.end() ? zit->second : 0;
              if (loop_depth <= zdepth) return;
              CellUpdate& u = updates[c];
              if ((op.flags & kCompensated) != 0 &&
                  has_comp_cell(bwd, target)) {
                u.has_compensated = true;
              } else if (!u.uncomp_op.valid()) {
                u.uncomp_op = oi;
                u.uncomp_reg = r;
              }
            };
            if (op.kind == OpKind::AdjAccum &&
                static_cast<AdjMode>(op.sub) != AdjMode::Assign) {
              for (int k = 0; k < op.n_in; ++k) {
                if (adj_writes(op, k)) note(m.in(op, k));
              }
            } else if (op.kind == OpKind::CallKernel &&
                       is_backward_kernel_call(op.sub)) {
              const int n_fwd_in = static_cast<int>(op.law);
              const uint8_t amask = m.sites[op.aux].adjoint_mask;
              for (int k = 0; k < n_fwd_in && k < op.n_in && k < 8; ++k)
                if (((amask >> k) & 1u) != 0) note(m.in(op, k));
            }
          }
          const int next_depth =
              loop_depth +
              ((op.kind == OpKind::For || op.kind == OpKind::While) ? 1 : 0);
          for (int k = 0; k < op.n_regions; ++k)
            self(self, op.region_id(k), next_depth);
        }
        for (auto it = saved_zero.rbegin(); it != saved_zero.rend(); ++it) {
          if (it->second)
            cell_zero_depth[it->first] = *it->second;
          else
            cell_zero_depth.erase(it->first);
        }
      };
      walk_bwd(walk_bwd, bwd.body, 0);

      for (const auto& [cell, u] : updates) {
        if (u.uncomp_op.valid()) {
          return fail("kRequiresCompensatedAdjoint violation: adjoint cell " +
                          std::to_string(cell) +
                          " receives loop updates without compensated "
                          "accumulation",
                      FuncId{fi}, u.uncomp_reg, u.uncomp_op);
        }
      }
    }
    return true;
  }
};

[[noreturn]] void abort_verification(const Module& m, IrStage stage,
                                     const char* pass_name,
                                     const VerifyError& err) {
  std::string msg = "StanLIR IR verification failed";
  if (pass_name && *pass_name) {
    msg += " [";
    msg += pass_name;
    msg += "]";
  }
  msg += " (stage=";
  msg += ir_stage_name(stage);
  if (err.func.valid()) msg += ", fn=" + std::to_string(err.func.v);
  if (err.region.valid()) msg += ", region=" + std::to_string(err.region.v);
  if (err.op.valid()) {
    msg += ", op=" + std::to_string(err.op.v);
    if (err.op.v < m.num_ops()) {
      const Op op = m.op(err.op);
      if (static_cast<size_t>(op.kind) < kOpKindCount) {
        msg += " (";
        msg += op_kind_name(op.kind);
        msg += ")";
      }
    }
  }
  msg += "): ";
  msg += err.message;
  emit_diagnostic(msg);
#if defined(STANLI_NO_STDIO)
  // CRAN/R shared libraries forbid abort() (tools/check_no_stdio.sh).
  throw std::logic_error(msg);
#else
  std::abort();
#endif
}

thread_local bool g_verify_suppressed = false;

}  // namespace

ScopedVerifyIrSuppress::ScopedVerifyIrSuppress() : prev(g_verify_suppressed) {
  g_verify_suppressed = true;
}

ScopedVerifyIrSuppress::~ScopedVerifyIrSuppress() {
  g_verify_suppressed = prev;
}

bool verify_ir_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("STANLI_VERIFY_IR");
    if (env && *env) {
      if (env_falsy(env)) return false;
      if (env_truthy(env)) return true;
    }
#if !defined(NDEBUG)
    return true;
#else
    return false;
#endif
  }();
  return enabled;
}

bool verify_function(const Module& m, FuncId fn_id, IrStage stage,
                     VerifyError* err, const char* context) {
  Verifier v{m, stage, err, context, {}, false};
  return v.verify_one_function(fn_id);
}

bool verify_module(const Module& m, IrStage stage, VerifyError* err,
                   const char* context) {
  Verifier v{m, stage, err, context, {}, false};
  for (uint32_t fi = 0; fi < static_cast<uint32_t>(m.functions.size()); ++fi) {
    if (!v.verify_one_function(FuncId{fi})) return false;
  }
  if (stage != IrStage::High) {
    if (!v.verify_compensated_adjoint_contract()) return false;
    if (!v.verify_tape_pairing()) return false;
  }
  if (stage == IrStage::Core) {
    if (!v.verify_storage_layout()) return false;
  }
  return true;
}

void assert_module_valid(const Module& m, IrStage stage,
                         const char* pass_name) {
  if (!verify_ir_enabled() || g_verify_suppressed) return;
  VerifyError err;
  if (!verify_module(m, stage, &err, pass_name))
    abort_verification(m, stage, pass_name, err);
}

void assert_function_valid(const Module& m, FuncId fn_id, IrStage stage,
                           const char* pass_name) {
  if (!verify_ir_enabled() || g_verify_suppressed) return;
  VerifyError err;
  if (!verify_function(m, fn_id, stage, &err, pass_name))
    abort_verification(m, stage, pass_name, err);
}

}  // namespace ir
}  // namespace stanli
