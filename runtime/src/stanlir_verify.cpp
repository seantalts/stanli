// MLIR-style inter-pass IR verifier for StanLIR modules.
#include <stanli/stanlir_verify.hpp>

#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_block_plan.hpp>

#include <cctype>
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
    std::vector<ValueId> scope_vals;
    std::vector<ValueId> local_branch_vals;
    scope_vals.reserve(reg.args.size() + reg.ops.size());

    auto pop_scope = [&]() {
      for (ValueId v : scope_vals) in_scope[v.v] = 0;
      for (ValueId v : local_branch_vals) branch_in_scope[v.v] = 0;
    };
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
        pop_scope();
        return false;
      }
      if (!is_bwd && defined[a.v]) {
        pop_scope();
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
        pop_scope();
        return fail("OpId " + std::to_string(oi.v) + " out of range (ops=" +
                        std::to_string(m.num_ops()) + ")",
                    fn_id, r, oi);
      }
      const Op op = m.op(oi);
      if (static_cast<size_t>(op.kind) >= kOpKindCount) {
        pop_scope();
        return fail(
            "invalid OpKind " + std::to_string(static_cast<uint16_t>(op.kind)),
            fn_id, r, oi);
      }
      if (static_cast<size_t>(op.first_in) + op.n_in > m.operands.size()) {
        pop_scope();
        return fail("op input slice out of operands bounds", fn_id, r, oi);
      }
      if (static_cast<size_t>(op.first_out) + op.n_out > m.operands.size()) {
        pop_scope();
        return fail("op output slice out of operands bounds", fn_id, r, oi);
      }
      if (op.n_regions > 0 &&
          static_cast<size_t>(op.first_region) + op.n_regions >
              m.regions.size()) {
        pop_scope();
        return fail("op region slice out of regions bounds", fn_id, r, oi);
      }

      // Op table stage & arity conformance.
      if (!op_legal_in(op.kind, sm)) {
        pop_scope();
        return fail(std::string("op ") + op_kind_name(op.kind) +
                        " is illegal in stage " + ir_stage_name(stage),
                    fn_id, r, oi);
      }
      const OpTraits& tr = op_traits(op.kind);
      if (static_cast<int>(op.n_in) < tr.min_in ||
          (tr.max_in >= 0 && static_cast<int>(op.n_in) > tr.max_in)) {
        pop_scope();
        return fail(std::string("op ") + op_kind_name(op.kind) +
                        " has n_in=" + std::to_string(op.n_in) + " outside [" +
                        std::to_string(tr.min_in) + ", " +
                        std::to_string(tr.max_in) + "]",
                    fn_id, r, oi);
      }
      if (static_cast<int>(op.n_out) < tr.min_out ||
          (tr.max_out >= 0 && static_cast<int>(op.n_out) > tr.max_out)) {
        pop_scope();
        return fail(std::string("op ") + op_kind_name(op.kind) +
                        " has n_out=" + std::to_string(op.n_out) +
                        " outside [" + std::to_string(tr.min_out) + ", " +
                        std::to_string(tr.max_out) + "]",
                    fn_id, r, oi);
      }
      if (static_cast<int>(op.n_regions) != tr.regions) {
        pop_scope();
        return fail(std::string("op ") + op_kind_name(op.kind) +
                        " has n_regions=" + std::to_string(op.n_regions) +
                        ", expected " + std::to_string(tr.regions),
                    fn_id, r, oi);
      }

      // Check all input ValueIds and SSA lexical dominance.
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (!check_type(v, fn_id, r, oi)) {
          pop_scope();
          return false;
        }
        if (is_bwd) {
          if ((*bwd_defs)[v.v]) {
            if (!in_scope[v.v]) {
              pop_scope();
              return fail("SSA dominance violation in Bwd: ValueId " +
                              std::to_string(v.v) + " used out of scope",
                          fn_id, r, oi);
            }
          } else if (!non_bwd_defs[v.v] && !has_adj_cell(f, v)) {
            pop_scope();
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
              pop_scope();
              return fail("FwdBwd cell operand ValueId " + std::to_string(v.v) +
                              " has no valid adjoint cell",
                          fn_id, r, oi);
            }
          } else if (!defined[v.v] && !has_adj_cell(f, v)) {
            pop_scope();
            return fail("FwdBwd cell placeholder ValueId " +
                            std::to_string(v.v) + " not defined",
                        fn_id, r, oi);
          }
        } else if (is_fwdbwd && is_unused_primal_operand(m, op, k)) {
          if (!defined[v.v]) {
            pop_scope();
            return fail("FwdBwd unread primal placeholder ValueId " +
                            std::to_string(v.v) + " not defined",
                        fn_id, r, oi);
          }
        } else if (is_fwdbwd) {
          // Live value operands in FwdBwd must be lexically in scope, or
          // defined earlier in a sibling forward If branch within the same
          // enclosing scope (read by the matching reverse If branch).
          if (!in_scope[v.v] && !branch_in_scope[v.v]) {
            pop_scope();
            return fail("SSA dominance violation in FwdBwd: ValueId " +
                            std::to_string(v.v) +
                            " used before definition or out of scope",
                        fn_id, r, oi);
          }
        } else {
          if (!in_scope[v.v]) {
            pop_scope();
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
          pop_scope();
          return false;
        }
      }

      // Op-specific invariants (exhaustive switch for -Werror=switch-enum).
      const bool compensated = (op.flags & kCompensated) != 0;
      const bool adj_overwrite = (op.flags & kAdjOverwrite) != 0;
      const bool keep_unread = (op.flags & kKeepUnread) != 0;
      if (adj_overwrite && compensated) {
        pop_scope();
        return fail("op cannot carry both kAdjOverwrite and kCompensated",
                    fn_id, r, oi);
      }
      if (adj_overwrite && op.kind != OpKind::AdjAccum &&
          !(op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub))) {
        pop_scope();
        return fail(
            std::string(op_kind_name(op.kind)) + " cannot carry kAdjOverwrite",
            fn_id, r, oi);
      }
      if (keep_unread && (op.n_out == 0 || op.kind == OpKind::Yield ||
                          op.kind == OpKind::For || op.kind == OpKind::While ||
                          op.kind == OpKind::If || op.kind == OpKind::Const ||
                          op.kind == OpKind::Arg || op.kind == OpKind::Rng ||
                          op.kind == OpKind::AdjRead)) {
        pop_scope();
        return fail(std::string(op_kind_name(op.kind)) +
                        " cannot carry kKeepUnread (requires non-control "
                        "value-producing op)",
                    fn_id, r, oi);
      }
      switch (op.kind) {
        case OpKind::Const: {
          if (compensated) {
            pop_scope();
            return fail("Const cannot carry kCompensated", fn_id, r, oi);
          }
          const ValueId y = m.out(op, 0);
          const Type& t = m.types[y.v];
          const int64_t sz = t.size();
          if (sz < 0 || static_cast<size_t>(op.aux) + static_cast<size_t>(sz) >
                            m.pool.size()) {
            pop_scope();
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
                pop_scope();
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
                pop_scope();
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
          if (compensated) {
            pop_scope();
            return fail("Unary cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.sub >= static_cast<uint16_t>(UnaryOp::Count_)) {
            pop_scope();
            return fail("invalid UnaryOp sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          break;
        case OpKind::Binary:
          if (compensated) {
            pop_scope();
            return fail("Binary cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.sub >= static_cast<uint16_t>(BinaryOp::Count_)) {
            pop_scope();
            return fail("invalid BinaryOp sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          break;
        case OpKind::Ternary:
          if (compensated) {
            pop_scope();
            return fail("Ternary cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.sub >= static_cast<uint16_t>(TernaryOp::Count_)) {
            pop_scope();
            return fail("invalid TernaryOp sub " + std::to_string(op.sub),
                        fn_id, r, oi);
          }
          break;
        case OpKind::Cmp:
          if (compensated) {
            pop_scope();
            return fail("Cmp cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.sub >= static_cast<uint16_t>(CmpOp::Count_)) {
            pop_scope();
            return fail("invalid CmpOp sub " + std::to_string(op.sub), fn_id, r,
                        oi);
          }
          break;
        case OpKind::Reduce:
          if (compensated) {
            pop_scope();
            return fail("Reduce cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.sub >= static_cast<uint16_t>(ReduceOp::Count_)) {
            pop_scope();
            return fail("invalid ReduceOp sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          break;
        case OpKind::Cast:
          if (compensated) {
            pop_scope();
            return fail("Cast cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.sub >= static_cast<uint16_t>(CastOp::Count_)) {
            pop_scope();
            return fail("invalid CastOp sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          break;
        case OpKind::CallKernel: {
          if (op.aux >= m.sites.size()) {
            pop_scope();
            return fail("CallKernel SiteId " + std::to_string(op.aux) +
                            " out of bounds (sites=" +
                            std::to_string(m.sites.size()) + ")",
                        fn_id, r, oi);
          }
          if (op.sub >= kKernelCallCount) {
            pop_scope();
            return fail("invalid KernelCall sub " + std::to_string(op.sub),
                        fn_id, r, oi);
          }
          if (m.sites[op.aux].noexcept_call &&
              !calls_directly(m.sites[op.aux])) {
            pop_scope();
            return fail("CallKernel site " + std::to_string(op.aux) +
                            " is noexcept_call but may throw or needs a "
                            "context field that a direct call leaves unset",
                        fn_id, r, oi);
          }
          const KernelCall call = static_cast<KernelCall>(op.sub);
          if (stage == IrStage::High && call != KernelCall::Forward) {
            pop_scope();
            return fail("non-Forward CallKernel is illegal in stage High",
                        fn_id, r, oi);
          }
          if (f.multi_sweep && (call == KernelCall::BackwardPop ||
                                call == KernelCall::DensityBackwardPop)) {
            pop_scope();
            return fail("multi_sweep function cannot use popping CallKernel",
                        fn_id, r, oi);
          }
          if (is_backward_kernel_call(op.sub)) {
            const int n_fwd_in = static_cast<int>(op.law);
            if (2 * n_fwd_in > static_cast<int>(op.n_in) ||
                (static_cast<int>(op.n_in) - 2 * n_fwd_in) % 2 != 0) {
              pop_scope();
              return fail("backward CallKernel operand count invalid", fn_id, r,
                          oi);
            }
            const int n_fwd_out =
                (static_cast<int>(op.n_in) - 2 * n_fwd_in) / 2;
            const uint8_t amask = m.sites[op.aux].adjoint_mask;
            for (int k = 0; k < n_fwd_in; ++k) {
              if (((amask >> k) & 1u) == 0) continue;
              const ValueId in_v = m.in(op, k);
              if (!has_adj_cell(f, in_v)) continue;
              const uint32_t in_c = f.val_to_adj_cell[in_v.v];
              for (int j = 0; j < n_fwd_out; ++j) {
                const ValueId out_v = m.in(op, 2 * n_fwd_in + j);
                if (has_adj_cell(f, out_v) &&
                    f.val_to_adj_cell[out_v.v] == in_c) {
                  pop_scope();
                  return fail(
                      "backward CallKernel writable input aliases output "
                      "adjoint cell",
                      fn_id, r, oi);
                }
              }
            }
          }
          if (compensated) {
            if (!is_backward_kernel_call(op.sub)) {
              pop_scope();
              return fail("only backward CallKernel may carry kCompensated",
                          fn_id, r, oi);
            }
            const int n_fwd_in = static_cast<int>(op.law);
            const uint8_t amask = m.sites[op.aux].adjoint_mask;
            bool any_comp = false;
            for (int k = 0; k < n_fwd_in; ++k) {
              if (((amask >> k) & 1u) != 0 && has_comp_cell(f, m.in(op, k)))
                any_comp = true;
            }
            if (!any_comp) {
              pop_scope();
              return fail(
                  "kCompensated backward CallKernel has no target "
                  "with valid comp_cell",
                  fn_id, r, oi);
            }
          }
          if (adj_overwrite) {
            const KernelSite& site = m.sites[op.aux];
            const bool is_dens =
                op.sub ==
                    static_cast<uint16_t>(KernelCall::DensityBackwardPop) ||
                op.sub ==
                    static_cast<uint16_t>(KernelCall::DensityBackwardRead);
            if (!is_dens && site.adj_overwrite == nullptr) {
              pop_scope();
              return fail("CallKernel opcode does not support kAdjOverwrite",
                          fn_id, r, oi);
            }
            const AdjOpEffects eff =
                decode_adj_op_effects(m, f, cur_cell_len, op);
            if (eff.writes.empty()) {
              pop_scope();
              return fail("kAdjOverwrite CallKernel writes no adjoint cell",
                          fn_id, r, oi);
            }
            if (!eff.can_overwrite) {
              pop_scope();
              return fail(
                  "kAdjOverwrite CallKernel lacks distinct full-cell write "
                  "coverage",
                  fn_id, r, oi);
            }
          }
          break;
        }
        case OpKind::Rng:
          if (compensated) {
            pop_scope();
            return fail("Rng cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.aux >= m.sites.size()) {
            pop_scope();
            return fail("Rng SiteId " + std::to_string(op.aux) +
                            " out of bounds (sites=" +
                            std::to_string(m.sites.size()) + ")",
                        fn_id, r, oi);
          }
          if (op.sub >= kKernelCallCount) {
            pop_scope();
            return fail("invalid Rng KernelCall sub " + std::to_string(op.sub),
                        fn_id, r, oi);
          }
          break;
        case OpKind::Reject:
        case OpKind::FatalError:
        case OpKind::Print:
          if (compensated) {
            pop_scope();
            return fail("message op cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.aux >= m.messages.size()) {
            pop_scope();
            return fail(std::string(op_kind_name(op.kind)) + " message index " +
                            std::to_string(op.aux) +
                            " out of bounds (messages=" +
                            std::to_string(m.messages.size()) + ")",
                        fn_id, r, oi);
          }
          break;
        case OpKind::CheckIndex: {
          if (compensated) {
            pop_scope();
            return fail("CheckIndex cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.sub != 0 &&
              static_cast<size_t>(op.sub - 1) >= m.messages.size()) {
            pop_scope();
            return fail("CheckIndex message index " +
                            std::to_string(op.sub - 1) +
                            " out of bounds (messages=" +
                            std::to_string(m.messages.size()) + ")",
                        fn_id, r, oi);
          }
          if (m.types[m.in(op, 0).v].size() != 1) {
            pop_scope();
            return fail("CheckIndex input must be scalar", fn_id, r, oi);
          }
          const Type& out_t = m.types[m.out(op, 0).v];
          if (out_t.size() != 1 || out_t.elem != Elem::I32) {
            pop_scope();
            return fail("CheckIndex output must be scalar I32", fn_id, r, oi);
          }
          break;
        }
        case OpKind::Yield:
          if (compensated) {
            pop_scope();
            return fail("Yield cannot carry kCompensated", fn_id, r, oi);
          }
          if (is_body) {
            pop_scope();
            return fail("Yield is not allowed in function body region", fn_id,
                        r, oi);
          }
          if (pos + 1 != reg.ops.size()) {
            pop_scope();
            return fail("Yield must be the last op in its region", fn_id, r,
                        oi);
          }
          break;
        case OpKind::For: {
          if (compensated) {
            pop_scope();
            return fail("For cannot carry kCompensated", fn_id, r, oi);
          }
          const RegionId r0 = op.region_id(0);
          if (!verify_region(fn_id, f, r0, false, loop_depth + 1, visited_reg,
                             defined, in_scope, branch_in_scope, nullptr,
                             bwd_defs)) {
            pop_scope();
            return false;
          }
          const Region& body = m.regions[r0.v];
          if (body.ops.empty() || m.op(body.ops.back()).kind != OpKind::Yield) {
            pop_scope();
            return fail("For body region must end with Yield", fn_id, r0, oi);
          }
          const Op y = m.op(body.ops.back());
          if ((op.law & kForChunkReduce) != 0) {
            if ((op.law & kForBlock) == 0 || (op.law & kForReverse) != 0 ||
                (op.law & kLoopPushTrip) != 0 || op.n_out != 0) {
              pop_scope();
              return fail(
                  "kForChunkReduce requires forward kForBlock For without "
                  "kLoopPushTrip or carried outputs",
                  fn_id, r, oi);
            }
            if (!plan_block_loop(m, f, r0.v, nullptr)) {
              pop_scope();
              return fail(
                  "kForChunkReduce requires a block-planner-eligible For body",
                  fn_id, r, oi);
            }
          }
          if ((op.law & kForRowPanel) != 0 &&
              ((op.law & (kForReverse | kLoopPushTrip | kForBlock |
                          kForChunkReduce)) != 0 ||
               op.n_out != 0 || op.n_regions != 1)) {
            pop_scope();
            return fail(
                "kForRowPanel requires forward For with n_out=0, n_regions=1, "
                "and no kForReverse/kLoopPushTrip/kForBlock/kForChunkReduce",
                fn_id, r, oi);
          }
          if ((op.law & kForReverse) != 0) {
            if (stage == IrStage::High) {
              pop_scope();
              return fail("kForReverse For is illegal in stage High", fn_id, r,
                          oi);
            }
            if (op.n_in != 1 || op.n_out != 0) {
              pop_scope();
              return fail("kForReverse For must have n_in=1, n_out=0", fn_id, r,
                          oi);
            }
            if (!body.args.empty()) {
              pop_scope();
              return fail("kForReverse For body must have 0 args", fn_id, r0,
                          oi);
            }
            if (y.n_in != 0) {
              pop_scope();
              return fail("kForReverse For Yield must have 0 operands", fn_id,
                          r0, body.ops.back());
            }
            if ((op.law & kForBlock) != 0 && op.aux != 0 &&
                op.aux - 1 >= m.regions.size()) {
              pop_scope();
              return fail(
                  "kForReverse kForBlock forward body RegionId out of "
                  "range",
                  fn_id, r, oi);
            }
          } else {
            if (op.n_in < 2) {
              pop_scope();
              return fail("forward For must have n_in >= 2 (lo, hi)", fn_id, r,
                          oi);
            }
            const int n_carry = static_cast<int>(op.n_in) - 2;
            if (static_cast<int>(op.n_out) != n_carry) {
              pop_scope();
              return fail("For n_out (" + std::to_string(op.n_out) +
                              ") must equal n_in - 2 (" +
                              std::to_string(n_carry) + ")",
                          fn_id, r, oi);
            }
            if (body.args.size() != static_cast<size_t>(1 + n_carry)) {
              pop_scope();
              return fail("For body arg count (" +
                              std::to_string(body.args.size()) +
                              ") must equal 1 + n_carry (" +
                              std::to_string(1 + n_carry) + ")",
                          fn_id, r0, oi);
            }
            if (m.types[body.args[0].v].elem != Elem::I32 ||
                m.types[body.args[0].v].size() != 1) {
              pop_scope();
              return fail("For induction variable must be scalar I32", fn_id,
                          r0, oi);
            }
            if (static_cast<int>(y.n_in) != n_carry) {
              pop_scope();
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
                pop_scope();
                return false;
              }
            }
          }
          if ((op.law & kForBlock) != 0) {
            if ((op.law & kForReverse) == 0 &&
                (op.n_out != 0 || body.args.size() != 1)) {
              pop_scope();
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
                  pop_scope();
                  return fail("kForBlock For body cannot contain nested loop",
                              fn_id, cur, boi);
                }
                if (bop.kind == OpKind::Print || bop.kind == OpKind::Rng ||
                    bop.kind == OpKind::FatalError) {
                  pop_scope();
                  return fail(
                      "kForBlock For body cannot contain Print, Rng, or "
                      "FatalError",
                      fn_id, cur, boi);
                }
                if (bop.kind == OpKind::CallKernel &&
                    bop.aux < m.sites.size() &&
                    (m.sites[bop.aux].stateful ||
                     m.sites[bop.aux].make_state != nullptr)) {
                  pop_scope();
                  return fail(
                      "kForBlock For body cannot contain stateful CallKernel",
                      fn_id, cur, boi);
                }
                if (bop.kind == OpKind::AdjZero &&
                    ((bop.law & kAdjZeroPrefix) != 0 ||
                     (bop.n_in >= 1 && m.types[m.in(bop, 0).v].size() != 1))) {
                  pop_scope();
                  return fail(
                      "kForBlock For body AdjZero must target scalar cell only",
                      fn_id, cur, boi);
                }
                for (int k = 0; k < bop.n_out; ++k) {
                  if (m.types[m.out(bop, k).v].size() != 1) {
                    pop_scope();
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
          if (compensated) {
            pop_scope();
            return fail("While cannot carry kCompensated", fn_id, r, oi);
          }
          const RegionId rb_id = op.region_id(0);
          const RegionId ra_id = op.region_id(1);
          if (!verify_region(fn_id, f, rb_id, false, loop_depth + 1,
                             visited_reg, defined, in_scope, branch_in_scope,
                             nullptr, bwd_defs) ||
              !verify_region(fn_id, f, ra_id, false, loop_depth + 1,
                             visited_reg, defined, in_scope, branch_in_scope,
                             nullptr, bwd_defs)) {
            pop_scope();
            return false;
          }
          const Region& rb = m.regions[rb_id.v];
          const Region& ra = m.regions[ra_id.v];
          if (rb.ops.empty() || m.op(rb.ops.back()).kind != OpKind::Yield) {
            pop_scope();
            return fail("While before region must end with Yield", fn_id, rb_id,
                        oi);
          }
          if (ra.ops.empty() || m.op(ra.ops.back()).kind != OpKind::Yield) {
            pop_scope();
            return fail("While after region must end with Yield", fn_id, ra_id,
                        oi);
          }
          const Op yb = m.op(rb.ops.back());
          const Op ya = m.op(ra.ops.back());
          if (rb.args.size() != op.n_in) {
            pop_scope();
            return fail("While before region arg count mismatch", fn_id, rb_id,
                        oi);
          }
          if (yb.n_in != static_cast<uint16_t>(1 + op.n_out)) {
            pop_scope();
            return fail("While before Yield arity mismatch", fn_id, rb_id,
                        rb.ops.back());
          }
          if (m.types[m.in(yb, 0).v].size() != 1) {
            pop_scope();
            return fail("While condition must be scalar", fn_id, rb_id,
                        rb.ops.back());
          }
          if (ra.args.size() != op.n_out) {
            pop_scope();
            return fail("While after region arg count mismatch", fn_id, ra_id,
                        oi);
          }
          if (ya.n_in != op.n_in) {
            pop_scope();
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
              pop_scope();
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
              pop_scope();
              return false;
            }
          }
          break;
        }
        case OpKind::If: {
          if (compensated) {
            pop_scope();
            return fail("If cannot carry kCompensated", fn_id, r, oi);
          }
          if (m.types[m.in(op, 0).v].size() != 1) {
            pop_scope();
            return fail("If condition must be scalar", fn_id, r, oi);
          }
          std::vector<ValueId> branch_defs;
          for (int br = 0; br < 2; ++br) {
            const RegionId br_id = op.region_id(br);
            if (!verify_region(fn_id, f, br_id, false, loop_depth, visited_reg,
                               defined, in_scope, branch_in_scope, &branch_defs,
                               bwd_defs)) {
              pop_scope();
              return false;
            }
            const Region& br_reg = m.regions[br_id.v];
            if (!br_reg.args.empty()) {
              pop_scope();
              return fail("If branch region must have 0 args", fn_id, br_id,
                          oi);
            }
            if (br_reg.ops.empty() ||
                m.op(br_reg.ops.back()).kind != OpKind::Yield) {
              pop_scope();
              return fail("If branch region must end with Yield", fn_id, br_id,
                          oi);
            }
            const Op y = m.op(br_reg.ops.back());
            if (y.n_in != op.n_out) {
              pop_scope();
              return fail("If branch Yield arity (" + std::to_string(y.n_in) +
                              ") must equal If n_out (" +
                              std::to_string(op.n_out) + ")",
                          fn_id, br_id, br_reg.ops.back());
            }
            for (int k = 0; k < op.n_out; ++k) {
              if (!verify_yield_types(fn_id, br_id, br_reg.ops.back(),
                                      "If branch yield/out", m.in(y, k),
                                      m.out(op, k))) {
                pop_scope();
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
          if (compensated) {
            pop_scope();
            return fail("TapePop op cannot carry kCompensated", fn_id, r, oi);
          }
          if (f.multi_sweep) {
            pop_scope();
            return fail(std::string("multi_sweep function cannot use ") +
                            op_kind_name(op.kind) + " (must use TapeRead*)",
                        fn_id, r, oi);
          }
          break;
        case OpKind::AdjZero:
          if (compensated) {
            pop_scope();
            return fail("AdjZero cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.law & kAdjZeroPrefix) {
            if (op.n_in != 0 || (op.law & kInsertRun) != 0 ||
                static_cast<int64_t>(op.aux) > f.n_adj) {
              pop_scope();
              return fail("malformed kAdjZeroPrefix AdjZero", fn_id, r, oi);
            }
            break;
          }
          if (op.n_in < 1 || !has_adj_cell(f, m.in(op, 0))) {
            pop_scope();
            return fail("AdjZero operand 0 has no valid adjoint cell", fn_id, r,
                        oi);
          }
          if (op.law & kAdjZeroRange) {
            if (op.n_in != 3 || (op.law & kInsertRun) != 0 ||
                m.type(m.in(op, 1)).size() != 1 ||
                m.type(m.in(op, 2)).size() != 1) {
              pop_scope();
              return fail("malformed kAdjZeroRange AdjZero", fn_id, r, oi);
            }
            break;
          }
          if (op.law & kInsertRun) {
            if (op.n_in != 2 || m.type(m.in(op, 1)).size() != 1 ||
                op.aux == 0 || (int64_t)op.aux > m.type(m.in(op, 0)).size()) {
              pop_scope();
              return fail("malformed kInsertRun AdjZero", fn_id, r, oi);
            }
          }
          break;
        case OpKind::AdjRead:
          if (compensated) {
            pop_scope();
            return fail("AdjRead cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.n_in < 1 || !has_adj_cell(f, m.in(op, 0))) {
            pop_scope();
            return fail("AdjRead operand 0 has no valid adjoint cell", fn_id, r,
                        oi);
          }
          break;
        case OpKind::AdjAccum: {
          if (op.sub >= static_cast<uint16_t>(AdjMode::Count_)) {
            pop_scope();
            return fail("invalid AdjMode sub " + std::to_string(op.sub), fn_id,
                        r, oi);
          }
          if (stage == IrStage::Core &&
              static_cast<AdjMode>(op.sub) == AdjMode::ReduceRule) {
            pop_scope();
            return fail("AdjMode::ReduceRule is illegal in stage Core", fn_id,
                        r, oi);
          }
          bool any_comp = false;
          for (int k = 0; k < op.n_in; ++k) {
            if (!adj_writes(op, k)) continue;
            const ValueId target = m.in(op, k);
            if (!has_adj_cell(f, target)) {
              pop_scope();
              return fail("AdjAccum written operand " + std::to_string(k) +
                              " has no valid adjoint cell",
                          fn_id, r, oi);
            }
            if (has_comp_cell(f, target)) any_comp = true;
          }
          if (compensated && !any_comp) {
            pop_scope();
            return fail(
                "kCompensated AdjAccum has no target with valid "
                "comp_cell",
                fn_id, r, oi);
          }
          if (adj_overwrite) {
            if (!adj_accum_supports_overwrite(op)) {
              pop_scope();
              return fail("AdjAccum mode does not support kAdjOverwrite", fn_id,
                          r, oi);
            }
            const AdjOpEffects eff =
                decode_adj_op_effects(m, f, cur_cell_len, op);
            if (eff.writes.empty()) {
              pop_scope();
              return fail("kAdjOverwrite AdjAccum writes no adjoint cell",
                          fn_id, r, oi);
            }
            if (!eff.can_overwrite) {
              pop_scope();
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
          if (compensated) {
            pop_scope();
            return fail("Insert cannot carry kCompensated", fn_id, r, oi);
          }
          if (op.law & kInsertSkipBase) {
            if (op.n_in != 3 || (op.law & (kInsertRun | kInsertSaveOld)) != 0 ||
                m.type(m.in(op, 0)).size() < 1) {
              pop_scope();
              return fail("malformed kInsertSkipBase Insert", fn_id, r, oi);
            }
          }
          if (op.law & kInsertRun) {
            if (op.n_in != 3 || m.type(m.in(op, 1)).size() != 1 ||
                m.type(m.in(op, 2)).size() < 1 ||
                m.type(m.in(op, 2)).size() > m.type(m.in(op, 0)).size()) {
              pop_scope();
              return fail("malformed kInsertRun Insert", fn_id, r, oi);
            }
          }
          break;
        case OpKind::Gather:
          if (compensated) {
            pop_scope();
            return fail("Gather cannot carry kCompensated", fn_id, r, oi);
          }
          if (!(op.law & kGatherRun) && op.n_in == 2 && op.n_out == 1) {
            const Type idx_t = m.type(m.in(op, 1));
            const Type out_t = m.type(m.out(op, 0));
            if (idx_t.size() != out_t.size()) {
              pop_scope();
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
          if (compensated) {
            pop_scope();
            return fail(std::string(op_kind_name(op.kind)) +
                            " cannot carry kCompensated",
                        fn_id, r, oi);
          }
          break;
        case OpKind::CustomVjp: {
          // Inputs: aux differentiable arguments, then one primal result
          // per output. The pullback takes one adjoint per output and
          // yields one adjoint per differentiable argument.
          const int n_diff = static_cast<int>(op.aux);
          if (compensated || n_diff < 1 || n_diff + op.n_out != op.n_in) {
            pop_scope();
            return fail(
                "CustomVjp needs aux >= 1 differentiable arguments "
                "and one primal result per output",
                fn_id, r, oi);
          }
          for (int k = 0; k < op.n_out; ++k)
            if (!verify_yield_types(fn_id, r, oi, "CustomVjp primal/out",
                                    m.in(op, n_diff + k), m.out(op, k))) {
              pop_scope();
              return false;
            }
          const RegionId pb_id = op.region_id(0);
          std::vector<ValueId> branch_defs;
          if (!verify_region(fn_id, f, pb_id, false, loop_depth, visited_reg,
                             defined, in_scope, branch_in_scope, &branch_defs,
                             bwd_defs)) {
            pop_scope();
            return false;
          }
          const Region& pb = m.regions[pb_id.v];
          if (pb.args.size() != static_cast<size_t>(op.n_out)) {
            pop_scope();
            return fail("CustomVjp pullback needs one argument per output",
                        fn_id, pb_id, oi);
          }
          for (int k = 0; k < op.n_out; ++k)
            if (!verify_yield_types(fn_id, pb_id, oi, "CustomVjp out/adjoint",
                                    m.out(op, k),
                                    pb.args[static_cast<size_t>(k)])) {
              pop_scope();
              return false;
            }
          if (pb.ops.empty() || m.op(pb.ops.back()).kind != OpKind::Yield ||
              m.op(pb.ops.back()).n_in != n_diff) {
            pop_scope();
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
              pop_scope();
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
                pop_scope();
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
          pop_scope();
          return fail("invalid OpKind::Count_", fn_id, r, oi);
      }

      // Define op outputs into current lexical scope.
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId y = m.out(op, k);
        if (!is_bwd && defined[y.v]) {
          pop_scope();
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
          pop_scope();
          return false;
        }
        if (is_bwd) {
          if ((*bwd_defs)[res.v] && !in_scope[res.v]) {
            pop_scope();
            return fail("function result ValueId " + std::to_string(res.v) +
                            " not in body scope",
                        fn_id, r);
          }
        } else if (!in_scope[res.v]) {
          pop_scope();
          return fail("function result ValueId " + std::to_string(res.v) +
                          " not defined in body scope",
                      fn_id, r);
        }
      }
    }

    pop_scope();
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

  // Verifies that every adjoint cell >= n_adj_entry is guaranteed initialized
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

    auto check_region = [&](auto&& self, RegionId r, std::vector<uint8_t>& cur,
                            std::vector<RangeInit>& rinit,
                            bool& reachable) -> bool {
      for (OpId oi : m.regions[r.v].ops) {
        if (!reachable) break;
        const Op op = m.op(oi);
        if (op.kind == OpKind::Reject || op.kind == OpKind::FatalError) {
          reachable = false;
          break;
        }
        if (op.kind == OpKind::If) {
          std::vector<uint8_t> t_init = cur, e_init = cur;
          std::vector<RangeInit> t_range = rinit, e_range = rinit;
          bool t_reach = true, e_reach = true;
          if (!self(self, op.region_id(0), t_init, t_range, t_reach))
            return false;
          if (!self(self, op.region_id(1), e_init, e_range, e_reach))
            return false;
          if (t_reach && e_reach) {
            for (uint32_t c = 0; c < nc; ++c) {
              cur[c] = t_init[c] & e_init[c];
              if (cur[c]) {
                rinit[c] = {};
              } else if (t_range[c].valid && e_range[c].valid &&
                         t_range[c].lo.v == e_range[c].lo.v &&
                         t_range[c].hi.v == e_range[c].hi.v) {
                rinit[c] = {t_range[c].lo, t_range[c].hi,
                            (t_range[c].lse_vec.v == e_range[c].lse_vec.v)
                                ? t_range[c].lse_vec
                                : ValueId{},
                            true,
                            t_range[c].lse_popped && e_range[c].lse_popped};
              } else if (t_init[c] && e_range[c].valid) {
                rinit[c] = e_range[c];
              } else if (e_init[c] && t_range[c].valid) {
                rinit[c] = t_range[c];
              } else {
                rinit[c] = {};
              }
            }
          } else if (t_reach) {
            cur = std::move(t_init);
            rinit = std::move(t_range);
          } else if (e_reach) {
            cur = std::move(e_init);
            rinit = std::move(e_range);
          } else {
            reachable = false;
          }
          continue;
        }
        if (op.kind == OpKind::For || op.kind == OpKind::While) {
          for (int k = 0; k < op.n_regions; ++k) {
            std::vector<uint8_t> loop_init = cur;
            std::vector<RangeInit> loop_range = rinit;
            bool loop_reach = true;
            if (!self(self, op.region_id(k), loop_init, loop_range, loop_reach))
              return false;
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
            for (uint32_t c = 0; c < nc; ++c) {
              if (f.adj_cell_offset[c] + cell_len[c] <= eff.prefix_zero_len) {
                cur[c] = 1;
                rinit[c] = {};
              }
            }
          } else if ((op.law & kAdjZeroRange) != 0) {
            // Partial range zero does not establish whole-cell initialization;
            // track the exact bound pair so only matching ranged LSE backward
            // pops (and subsequent InsertPull reads) may touch this cell.
            for (const AdjOpEffects::Write& w : eff.writes) {
              if (!cur[w.cell])
                rinit[w.cell] = {m.in(op, 1), m.in(op, 2), ValueId{}, true,
                                 false};
            }
          } else if (eff.unconditional_overwrite && eff.can_overwrite) {
            for (const AdjOpEffects::Write& w : eff.writes) {
              const int64_t lo = f.adj_cell_offset[w.cell];
              const int64_t hi = lo + cell_len[w.cell];
              for (uint32_t c = 0; c < nc; ++c) {
                if (f.adj_cell_offset[c] >= lo &&
                    f.adj_cell_offset[c] + cell_len[c] <= hi) {
                  cur[c] = 1;
                  rinit[c] = {};
                }
              }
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
              const int64_t hi = lo + cell_len[w.cell];
              for (uint32_t c = 0; c < nc; ++c) {
                if (f.adj_cell_offset[c] >= lo &&
                    f.adj_cell_offset[c] + cell_len[c] <= hi) {
                  cur[c] = 1;
                  rinit[c] = {};
                }
              }
            }
          } else {
            for (const AdjOpEffects::Write& w : eff.writes) {
              if (!cur[w.cell]) {
                if (is_matching_ranged_lse(op, w.cell, rinit[w.cell])) {
                  rinit[w.cell].lse_popped = true;
                  rinit[w.cell].lse_vec = m.in(op, 0);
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
    if (!check_region(check_region, f.body, init, range_init_root, reachable))
      return false;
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
          if (op.kind == OpKind::AdjZero && op.n_in >= 1 &&
              has_adj_cell(bwd, m.in(op, 0))) {
            record_reset(bwd.val_to_adj_cell[m.in(op, 0).v], loop_depth,
                         saved_zero);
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
              for (int k = 0; k < n_fwd_in && k < op.n_in; ++k)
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
        if (!u.has_compensated) {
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

}  // namespace

bool verify_ir_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("STANLI_VERIFY_IR");
    if (env && *env) {
      if (env_falsy(env)) return false;
      if (env_truthy(env)) return true;
    }
#if !defined(NDEBUG) || defined(STANLI_VERIFY_IR_DEFAULT)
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
  }
  return true;
}

void assert_module_valid(const Module& m, IrStage stage,
                         const char* pass_name) {
  if (!verify_ir_enabled()) return;
  VerifyError err;
  if (!verify_module(m, stage, &err, pass_name))
    abort_verification(m, stage, pass_name, err);
}

void assert_function_valid(const Module& m, FuncId fn_id, IrStage stage,
                           const char* pass_name) {
  if (!verify_ir_enabled()) return;
  VerifyError err;
  if (!verify_function(m, fn_id, stage, &err, pass_name))
    abort_verification(m, stage, pass_name, err);
}

}  // namespace ir
}  // namespace stanli
