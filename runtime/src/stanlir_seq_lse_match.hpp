#pragma once

#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <cstdint>
#include <functional>
#include <vector>

namespace stanli {
namespace ir {
namespace seq_lse {

inline bool is_lse_site(const Module& m, uint32_t site_idx) {
  return site_idx < m.sites.size() &&
         m.sites[site_idx].opcode == OP_LOG_SUM_EXP;
}

inline bool is_plain_insert(const Op& op) {
  return op.kind == OpKind::Insert && op.n_in == 3 &&
         (op.law & (kInsertRun | kInsertSaveOld)) == 0;
}

inline bool const_exact(const Module& m, const std::vector<OpId>& def_op,
                        ValueId v, double* out) {
  if (!v.valid() || v.v >= def_op.size() || v.v >= m.types.size() ||
      m.types[v.v].size() != 1)
    return false;
  const OpId oi = def_op[v.v];
  if (!oi.valid()) return false;
  const Op d = m.op(oi);
  if (d.kind != OpKind::Const || d.n_out != 1 || d.aux >= m.pool.size())
    return false;
  *out = m.pool[d.aux];
  return true;
}

inline bool is_const_eq(const Module& m, const std::vector<OpId>& def_op,
                        ValueId v, double want) {
  double x = 0.0;
  return const_exact(m, def_op, v, &x) && x == want;
}

inline ValueId strip_check(const Module& m, const std::vector<OpId>& def_op,
                           ValueId v) {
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
}

inline bool is_int_offset(const Module& m, const std::vector<OpId>& def_op,
                          ValueId v, ValueId base, double delta) {
  v = strip_check(m, def_op, v);
  if (!v.valid() || v.v >= def_op.size() || !def_op[v.v].valid()) return false;
  const Op d = m.op(def_op[v.v]);
  if (d.kind != OpKind::Binary || d.n_in != 2) return false;
  if (static_cast<BinaryOp>(d.sub) == BinaryOp::IAdd) {
    return (strip_check(m, def_op, m.in(d, 0)).v == base.v &&
            is_const_eq(m, def_op, m.in(d, 1), delta)) ||
           (strip_check(m, def_op, m.in(d, 1)).v == base.v &&
            is_const_eq(m, def_op, m.in(d, 0), delta));
  }
  if (static_cast<BinaryOp>(d.sub) == BinaryOp::ISub) {
    return strip_check(m, def_op, m.in(d, 0)).v == base.v &&
           is_const_eq(m, def_op, m.in(d, 1), -delta);
  }
  return false;
}

template <typename Pred>
inline bool is_bound_from(const Module& m, const std::vector<OpId>& def_op,
                          ValueId v, Pred&& pred) {
  if (pred(v)) return true;
  if (!v.valid() || v.v >= def_op.size() || !def_op[v.v].valid()) return false;
  const Op d = m.op(def_op[v.v]);
  if (d.kind == OpKind::Cast && static_cast<CastOp>(d.sub) == CastOp::ToF64 &&
      d.n_in == 1) {
    v = m.in(d, 0);
    if (pred(v)) return true;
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
    if (yop.kind != OpKind::Yield || slot >= yop.n_in || !pred(m.in(yop, slot)))
      return false;
  }
  return true;
}

inline bool is_bound_from_const(const Module& m,
                                const std::vector<OpId>& def_op, ValueId v,
                                double want) {
  return is_bound_from(
      m, def_op, v, [&](ValueId x) { return is_const_eq(m, def_op, x, want); });
}

inline bool is_bound_from_k(const Module& m, const std::vector<OpId>& def_op,
                            ValueId v, ValueId k_out) {
  return is_bound_from(m, def_op, v, [&](ValueId x) {
    return strip_check(m, def_op, x).v == k_out.v;
  });
}

inline bool is_ranged_lse_call(const Module& m, const std::vector<OpId>& def_op,
                               const Op& op, ValueId vec_out, ValueId k_out,
                               bool allow_bwd) {
  if (op.kind != OpKind::CallKernel || !is_lse_site(m, op.aux)) return false;
  const bool fwd =
      op.sub == static_cast<uint16_t>(KernelCall::Forward) ||
      op.sub == static_cast<uint16_t>(KernelCall::ForwardSaveScratch);
  const bool bwd =
      allow_bwd && (op.sub == static_cast<uint16_t>(KernelCall::BackwardPop) ||
                    op.sub == static_cast<uint16_t>(KernelCall::BackwardRead));
  if (!((fwd && op.n_in == 3) || (bwd && op.n_in >= 6))) return false;
  return m.in(op, 0).v == vec_out.v &&
         is_bound_from_const(m, def_op, m.in(op, 1), 1.0) &&
         is_bound_from_k(m, def_op, m.in(op, 2), k_out);
}

inline bool requires_stop_zero(const Module& m, const std::vector<OpId>& def_op,
                               ValueId b, ValueId stop_v, int depth) {
  if (depth <= 0 || !b.valid() || b.v >= def_op.size() || !def_op[b.v].valid())
    return false;
  const Op op = m.op(def_op[b.v]);
  if (op.kind == OpKind::Cmp && static_cast<CmpOp>(op.sub) == CmpOp::Eq &&
      op.n_in == 2) {
    return (m.in(op, 0).v == stop_v.v &&
            is_const_eq(m, def_op, m.in(op, 1), 0.0)) ||
           (m.in(op, 1).v == stop_v.v &&
            is_const_eq(m, def_op, m.in(op, 0), 0.0));
  }
  if (op.kind == OpKind::Binary &&
      static_cast<BinaryOp>(op.sub) == BinaryOp::And && op.n_in == 2) {
    return requires_stop_zero(m, def_op, m.in(op, 0), stop_v, depth - 1) ||
           requires_stop_zero(m, def_op, m.in(op, 1), stop_v, depth - 1);
  }
  return false;
}

inline bool match_while_body_insert(const Module& m,
                                    const std::vector<OpId>& def_op,
                                    RegionId body_r, bool strict,
                                    ValueId* out_ins_v = nullptr,
                                    RegionId* out_then_r = nullptr,
                                    ValueId* out_ins_idx = nullptr) {
  const auto& breg = m.regions[body_r.v];
  if (breg.args.size() != 3 || breg.ops.empty()) return false;
  const ValueId k_b = breg.args[0], vec_b = breg.args[1], stop_b = breg.args[2];
  const Op yop = m.op(breg.ops.back());
  if (yop.kind != OpKind::Yield || yop.n_in != 3) return false;
  const ValueId k_next = m.in(yop, 0), vec_next = m.in(yop, 1),
                stop_next = m.in(yop, 2);
  if (!is_int_offset(m, def_op, k_next, k_b, 1.0)) return false;
  if (!vec_next.valid() || vec_next.v >= def_op.size() ||
      !def_op[vec_next.v].valid())
    return false;
  const Op if_op = m.op(def_op[vec_next.v]);
  if (if_op.kind != OpKind::If || if_op.n_regions != 2 || if_op.n_out != 2)
    return false;
  if (strict) {
    if (m.out(if_op, 0).v != vec_next.v || m.out(if_op, 1).v != stop_next.v ||
        !requires_stop_zero(m, def_op, m.in(if_op, 0), stop_b, 1))
      return false;
  }
  const auto& then_ops = m.regions[if_op.region_id(0).v].ops;
  if (then_ops.empty()) return false;
  const Op ty = m.op(then_ops.back());
  if (ty.kind != OpKind::Yield || ty.n_in != 2) return false;
  if (strict && !is_const_eq(m, def_op, m.in(ty, 1), 0.0)) return false;
  const ValueId ins_v = m.in(ty, 0);
  if (!ins_v.valid() || ins_v.v >= def_op.size() || !def_op[ins_v.v].valid())
    return false;
  const Op ins_op = m.op(def_op[ins_v.v]);
  if (!is_plain_insert(ins_op) ||
      !is_int_offset(m, def_op, m.in(ins_op, 1), k_next, -1.0))
    return false;
  if (strict) {
    if (m.in(ins_op, 0).v != vec_b.v) return false;
    const auto& else_ops = m.regions[if_op.region_id(1).v].ops;
    if (else_ops.empty()) return false;
    const Op ey = m.op(else_ops.back());
    if (ey.kind != OpKind::Yield || ey.n_in != 2 || m.in(ey, 0).v != vec_b.v ||
        !is_const_eq(m, def_op, m.in(ey, 1), 1.0))
      return false;
    bool ok = true;
    auto check_refs = [&](auto&& self, RegionId cr) -> void {
      for (OpId oi : m.regions[cr.v].ops) {
        if (!ok) return;
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId x = m.in(op, k);
          if (x.v == vec_b.v) {
            if (!((oi == def_op[ins_v.v] || oi == else_ops.back()) && k == 0)) {
              ok = false;
              return;
            }
          } else if (x.v == ins_v.v) {
            if (!(oi == then_ops.back() && k == 0)) {
              ok = false;
              return;
            }
          } else if (x.v == vec_next.v) {
            if (!(oi == breg.ops.back() && k == 1)) {
              ok = false;
              return;
            }
          }
        }
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    check_refs(check_refs, body_r);
    if (!ok) return false;
  }
  if (out_ins_v) *out_ins_v = ins_v;
  if (out_then_r) *out_then_r = if_op.region_id(0);
  if (out_ins_idx) *out_ins_idx = m.in(ins_op, 1);
  return true;
}

}  // namespace seq_lse
}  // namespace ir
}  // namespace stanli
