// Stdlib density inlining pass (pass_inline_stdlib_densities) and
// speculative checked block-loop emission
// (emit_speculative_checked_block_loop), split out of stanlir_passes.cpp.
#include "stanlir_passes_internal.hpp"

#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stdlib_mir.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

namespace {

using pass_detail::inline_const_i1;
using pass_detail::ins_of;
using pass_detail::is_loop;
using pass_detail::len;
using pass_detail::stateful_kernel;
using pass_detail::walk_region;
using std::vector;

bool stdlib_region_always_rejects(const Module& m, RegionId rr) {
  for (OpId oi : m.region(rr).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Reject) return true;
    if (op.kind == OpKind::For && op.n_regions == 1 &&
        stdlib_region_always_rejects(m, op.region_id(0)))
      return true;
    if (op.kind == OpKind::If && op.n_regions == 2 &&
        stdlib_region_always_rejects(m, op.region_id(0)) &&
        stdlib_region_always_rejects(m, op.region_id(1)))
      return true;
  }
  return false;
}

// Rewrites a freshly emitted raw check sequence (containing If(cond){Reject})
// in `b.current_region()` starting at `start_idx` into a pure Elem::I1
// failure predicate `is_bad` (stripping the Reject branches).
ValueId extract_reject_pred_from_emitted(Builder& b, size_t start_idx) {
  Module& m = b.module();
  const RegionId r = b.current_region();
  std::vector<OpId> emitted(m.region(r).ops.begin() + (ptrdiff_t)start_idx,
                            m.region(r).ops.end());
  m.region(r).ops.resize(start_idx);

  ValueId pred{};
  auto or_pred = [&](ValueId c) {
    if (!pred.valid())
      pred = c;
    else
      pred = b.binary(BinaryOp::Or, pred, c);
  };

  auto process = [&](auto&& self, const std::vector<OpId>& ops) -> void {
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) continue;
      if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2 &&
          stdlib_region_always_rejects(m, op.region_id(0))) {
        or_pred(m.in(op, 0));
        const std::vector<OpId> else_ops = m.region(op.region_id(1)).ops;
        self(self, else_ops);
        continue;
      }
      m.region(r).ops.push_back(oi);
    }
  };
  process(process, emitted);
  return pred.valid() ? pred : inline_const_i1(b, false);
}

// Picks the single matching Reject op inside a stdlib check's always-rejecting
// region `r` given whether the named argument is a vector (`is_vec_name`).
OpId pick_check_reject_op(const Module& m, RegionId r, bool is_vec_name) {
  auto first_reject_in = [&](RegionId rr) -> OpId {
    for (OpId oi : m.region(rr).ops) {
      if (m.op(oi).kind == OpKind::Reject) return oi;
    }
    return OpId{};
  };
  OpId direct_rej{};
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2) {
      if (is_vec_name) {
        if (OpId r_vec = first_reject_in(op.region_id(0)); r_vec.valid())
          return r_vec;
      } else {
        if (OpId r_sca = first_reject_in(op.region_id(1)); r_sca.valid())
          return r_sca;
      }
      continue;
    }
    if (op.kind == OpKind::Reject && !direct_rej.valid()) direct_rej = oi;
  }
  return direct_rej;
}

// Rewrites a freshly emitted stdlib check sequence in `b.current_region()`
// starting at `start_idx` so every rejecting If(cond) has a single Reject +
// empty Yield in its then-arm (100% is_reject_only for kForBlock SIMD) and an
// empty else-arm (flattening any chained checks in else-arms sequentially).
void simplify_emitted_inline_check(Builder& b, size_t start_idx,
                                   bool is_vec_name) {
  Module& m = b.module();
  const RegionId r = b.current_region();
  std::vector<OpId> emitted(m.region(r).ops.begin() + (ptrdiff_t)start_idx,
                            m.region(r).ops.end());
  m.region(r).ops.resize(start_idx);

  auto process = [&](auto&& self, const std::vector<OpId>& ops) -> void {
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) continue;
      if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2 &&
          stdlib_region_always_rejects(m, op.region_id(0))) {
        const RegionId rt = op.region_id(0);
        const RegionId re = op.region_id(1);
        const OpId rej = pick_check_reject_op(m, rt, is_vec_name);
        if (rej.valid()) {
          // The reject, after the straight-line ops of the branch that
          // its message reads (constants the lowering made there).
          std::vector<OpId> defs;
          auto collect = [&](auto&& collect_self, RegionId rr) -> void {
            for (OpId o : m.region(rr).ops) {
              const Op& d = m.op(o);
              if (d.n_regions > 0) {
                for (uint32_t k = 0; k < d.n_regions; ++k)
                  collect_self(collect_self, d.region_id(k));
              } else if (d.kind != OpKind::Yield && d.kind != OpKind::Reject &&
                         d.n_out > 0) {
                defs.push_back(o);
              }
            }
          };
          collect(collect, rt);
          std::unordered_set<uint32_t> need;
          const Op& rop = m.op(rej);
          for (int k = 0; k < (int)rop.n_in; ++k) need.insert(m.in(rop, k).v);
          std::vector<OpId> kept;
          for (size_t k = defs.size(); k-- > 0;) {
            const Op& d = m.op(defs[k]);
            bool used = false;
            for (int j = 0; j < (int)d.n_out; ++j)
              used |= need.count(m.out(d, j).v) > 0;
            if (!used) continue;
            kept.push_back(defs[k]);
            for (int j = 0; j < (int)d.n_in; ++j) need.insert(m.in(d, j).v);
          }
          std::vector<OpId> new_then(kept.rbegin(), kept.rend());
          new_then.push_back(rej);
          if (!m.region(rt).ops.empty() &&
              m.op(m.region(rt).ops.back()).kind == OpKind::Yield)
            new_then.push_back(m.region(rt).ops.back());
          m.region(rt).ops = std::move(new_then);

          const std::vector<OpId> else_ops = m.region(re).ops;
          std::vector<OpId> new_else;
          if (!else_ops.empty() && m.op(else_ops.back()).kind == OpKind::Yield)
            new_else.push_back(else_ops.back());
          m.region(re).ops = std::move(new_else);

          m.region(r).ops.push_back(oi);
          self(self, else_ops);
          continue;
        }
      }
      m.region(r).ops.push_back(oi);
    }
  };
  process(process, emitted);
}

// ---- The densities that runtime/stdlib/scalar defines (stdlib_mir.hpp),
// lowered from the parts of their Stan functions.

ValueId as_i1(Builder& b, ValueId v) {
  const Elem e = b.module().type(v).elem;
  if (e == Elem::I1) return v;
  return b.cmp(CmpOp::Ne, v,
               e == Elem::I32 ? b.constant_i32(0) : b.constant(0.0));
}

// Stan Math's return of 0 for a propto call with no autodiff argument.
bool propto_returns(const StdlibDensity& d, uint32_t active, bool propto) {
  return !d.no_propto && propto && (active & d.propto_args) == 0;
}

ValueId emit_mir_density(const StdlibDensity& d, Builder& b, uint32_t fn,
                         const std::vector<ValueId>& args, uint32_t active,
                         bool propto) {
  const bool zero = propto_returns(d, active, propto);
  if (zero && d.order == StdlibDensity::Order::AfterBoth)
    return b.constant(0.0);
  StdlibPartCall call;
  call.funs = d.funs;
  call.args = args;
  call.autodiff = active;
  call.propto = propto;
  for (const StdlibDensity::Check& c : d.checks)
    lower_stdlib_part(b, fn, c.fn, call);
  if (zero) return b.constant(0.0);
  if (!d.support) return lower_stdlib_part(b, fn, d.terms, call);
  const ValueId outside = as_i1(b, lower_stdlib_part(b, fn, *d.support, call));
  return b.if_else(
      outside,
      [&]() -> std::vector<ValueId> {
        return {b.constant(-std::numeric_limits<double>::infinity())};
      },
      [&]() -> std::vector<ValueId> {
        return {lower_stdlib_part(b, fn, d.terms, call)};
      })[0];
}

// The arguments of a call at trip `iv` that `mask` names (all of them for
// 0): an element of each container, the scalars themselves. The others stay
// invalid, which the lowering reads as 0.
StdlibPartCall density_elems(const StdlibDensity& d, Builder& b,
                             const std::vector<ValueId>& args,
                             const std::vector<bool>& is_vec, ValueId iv,
                             uint32_t mask, uint32_t active, bool propto) {
  StdlibPartCall call;
  call.funs = d.funs;
  call.autodiff = active;
  call.propto = propto;
  call.args.resize(args.size());
  for (size_t k = 0; k < args.size(); ++k) {
    if (mask != 0u && ((mask >> k) & 1u) == 0u) continue;
    if (!is_vec[k]) {
      call.args[k] = args[k];
      continue;
    }
    Type et = Type::scalar(b.module().type(args[k]).elem);
    et.flags = (uint8_t)(b.module().type(args[k]).flags & kStaticVar);
    call.args[k] = b.emit1(OpKind::Extract, 0, {args[k], iv}, et, 0, 0, 0u);
  }
  return call;
}

// A vectorized call (N > 1) as emit_speculative_checked_block_loop's
// checked loop: each check over every element in argument order, then the
// support, then the terms, summed (a _cdf multiplies them). With
// `to_target` the sum goes to the target and the result is invalid;
// otherwise the result is the call's value.
ValueId emit_mir_density_vec(const StdlibDensity& d, Builder& b, uint32_t fn,
                             const std::vector<ValueId>& args, int64_t N,
                             uint32_t active, bool propto, bool to_target,
                             uint8_t target_add_flags, uint32_t data_mask) {
  const bool zero = propto_returns(d, active, propto);
  if (zero && d.order == StdlibDensity::Order::AfterBoth)
    return to_target ? ValueId{} : b.constant(0.0);
  const size_t K = args.size();
  std::vector<bool> is_vec(K);
  uint32_t vec_mask = 0;
  for (size_t k = 0; k < K; ++k) {
    is_vec[k] = len(b.module(), args[k]) > 1;
    if (is_vec[k]) vec_mask |= 1u << k;
  }
  const auto elems = [&d, args, is_vec, active, propto](
                         Builder& bb, ValueId iv,
                         uint32_t mask) -> StdlibPartCall {
    return density_elems(d, bb, args, is_vec, iv, mask, active, propto);
  };
  // A product has no TargetAdd form: the loop yields it, and the target
  // takes the value.
  const bool yield_value = !to_target || d.multiplicative;
  ValueId value{};
  SpeculativeCheckedLoopSpec spec;
  spec.lo = b.constant_i32(0);
  spec.hi = b.constant_i32((int32_t)(N - 1));
  spec.target_add_flags = target_add_flags;
  spec.out_value = yield_value ? &value : nullptr;
  spec.product = d.multiplicative;
  for (const StdlibDensity::Check& c : d.checks) {
    const bool vec_name = is_vec[(size_t)c.named];
    SpeculativeArgCheck chk;
    chk.is_scalar = (vec_mask & c.args) == 0u;
    chk.is_data = (c.args & ~data_mask) == 0u;
    chk.is_bad = [&, elems](Builder& bb, ValueId iv) -> ValueId {
      const size_t start = bb.module().region(bb.current_region()).ops.size();
      lower_stdlib_part(bb, fn, c.fn, elems(bb, iv, c.args));
      return extract_reject_pred_from_emitted(bb, start);
    };
    const auto at = [&, elems, vec_name](Builder& bb, ValueId iv) {
      StdlibPartCall call = elems(bb, iv, c.args);
      if (vec_name)
        call.idx = bb.binary(BinaryOp::IAdd, iv, bb.constant_i32(1));
      lower_stdlib_part(bb, fn, c.fn, call);
    };
    chk.reject_at = at;
    chk.emit_inline_check = [&, at, vec_name](Builder& bb, ValueId iv) {
      const size_t start = bb.module().region(bb.current_region()).ops.size();
      at(bb, iv);
      simplify_emitted_inline_check(bb, start, vec_name);
    };
    spec.checks.push_back(std::move(chk));
  }
  if (!zero && d.support) {
    spec.oos_is_scalar = (vec_mask & d.support_args) == 0u;
    spec.oos_is_data = (d.support_args & ~data_mask) == 0u;
    spec.is_outside_support = [&, elems](Builder& bb, ValueId iv) -> ValueId {
      return as_i1(bb, lower_stdlib_part(bb, fn, *d.support,
                                         elems(bb, iv, d.support_args)));
    };
  }
  if (!zero)
    spec.emit_body = [&, elems](Builder& bb, ValueId iv) -> ValueId {
      return lower_stdlib_part(bb, fn, d.terms, elems(bb, iv, 0u));
    };
  emit_speculative_checked_block_loop(b, spec);
  if (!to_target) return value;
  if (yield_value)
    b.emit(OpKind::TargetAdd, 0, {value}, {}, 0, 0,
           (uint8_t)(kEffect | target_add_flags));
  return ValueId{};
}

// An elementwise call (pass_reroll_densities makes them from unrolled scalar
// calls): element n of the result is the scalar call at element n, checks,
// support and terms, in element order, as those scalar calls ran.
ValueId emit_mir_density_elementwise(const StdlibDensity& d, Builder& b,
                                     uint32_t fn,
                                     const std::vector<ValueId>& args,
                                     int64_t M, uint32_t active, bool propto) {
  Module& m = b.module();
  std::vector<bool> is_vec(args.size());
  for (size_t k = 0; k < args.size(); ++k) is_vec[k] = len(m, args[k]) > 1;
  const ValueId init = b.emit1(OpKind::Broadcast, 0, {b.constant(0.0)},
                               Type::vec((int32_t)M, Elem::F64));
  ValueId carried_v{}, yielded{};
  const std::vector<ValueId> outs = b.for_loop(
      b.constant_i32(0), b.constant_i32((int32_t)(M - 1)), {init},
      [&](ValueId iv,
          const std::vector<ValueId>& carried) -> std::vector<ValueId> {
        carried_v = carried[0];
        const StdlibPartCall call =
            density_elems(d, b, args, is_vec, iv, 0u, active, propto);
        const ValueId lp =
            emit_mir_density(d, b, fn, call.args, active, propto);
        yielded = b.insert(carried[0], {iv}, lp);
        return {yielded};
      });
  const uint8_t var_flag = (uint8_t)(m.type(yielded).flags & kStaticVar);
  m.types[carried_v.v].flags = var_flag;
  m.types[outs[0].v].flags = var_flag;
  return outs[0];
}

// A call with an empty container returns the identity (0, or 1 for a
// _cdf). Every container of the call is empty, since the lowering checked
// their sizes, so only the checks that read no container can fail, and
// they run only when Stan Math checks before its return for an empty
// argument.
ValueId emit_mir_density_empty(const StdlibDensity& d, Builder& b, uint32_t fn,
                               const std::vector<ValueId>& args,
                               uint32_t active, bool propto) {
  uint32_t container_mask = 0;
  for (size_t k = 0; k < args.size(); ++k)
    if (len(b.module(), args[k]) != 1) container_mask |= 1u << k;
  if (d.order == StdlibDensity::Order::First) {
    StdlibPartCall call;
    call.funs = d.funs;
    call.args = args;
    call.autodiff = active;
    call.propto = propto;
    for (const StdlibDensity::Check& c : d.checks)
      if ((c.args & container_mask) == 0u) lower_stdlib_part(b, fn, c.fn, call);
  }
  return b.constant(d.multiplicative ? 1.0 : 0.0);
}

}  // namespace

namespace {

// The stdlib density that a kernel call computes, and how its integer
// arguments arrive: in the site's idata, or as runtime values of input 0
// (RuntimeIntDensity, planned in log_prob or unplanned in write_array).
// opcode is 0 for any other call.
struct DensityCallOf {
  uint16_t opcode = 0;
  DensityMode mode;
  const RuntimeIntDensity* ints = nullptr;
};
DensityCallOf density_call_of(const KernelSite& site) {
  DensityCallOf dc;
  if (site.opcode == OP_RUNTIME_INT_DENSITY) {
    if (site.udata == nullptr) return dc;
    dc.ints = static_cast<const RuntimeIntDensity*>(site.udata.get());
    dc.opcode = dc.ints->opcode();
    // write_array: no autodiff argument.
    dc.mode = dc.ints->planned() ? DensityMode::of(dc.ints->variant)
                                 : DensityMode{0, false, dc.ints->propto};
  } else {
    dc.opcode = site.opcode;
    dc.mode = DensityMode::of(site.variant);
  }
  if (stdlib_density_n_int(dc.opcode) < 0) dc.opcode = 0;
  return dc;
}

bool is_all_ones_group(const IntGroup& g) {
  if (g.count <= 0) return false;
  for (int64_t i = 0; i < g.count; ++i) {
    if (g.values[i] != 1) return false;
  }
  return true;
}

bool cond_proves_vec_abs_bounded(const Module& m,
                                 const pass_detail::FnInfo& info, ValueId cond,
                                 ValueId eta, double* out_bound = nullptr,
                                 bool* out_strict = nullptr) {
  const OpId cid = info.def(cond);
  if (!cid.valid()) return false;
  const Op cop = m.op(cid);
  auto is_finite_const = [&](ValueId v) -> bool {
    double val = 0.0;
    if (m.type(v).elem != Elem::F64 || m.type(v).size() != 1 ||
        !pass_detail::const_scalar(m, info, v, &val) || !std::isfinite(val) ||
        val < 0.0)
      return false;
    if (out_bound) *out_bound = val;
    return true;
  };
  auto is_i32_const = [&](ValueId v, int64_t* out) -> bool {
    double val = 0.0;
    if (m.type(v).elem != Elem::I32 || m.type(v).size() != 1 ||
        !pass_detail::const_scalar(m, info, v, &val))
      return false;
    *out = static_cast<int64_t>(val);
    return true;
  };
  auto is_i1_const_true = [&](ValueId v) -> bool {
    double val = 0.0;
    return m.type(v).elem == Elem::I1 && m.type(v).size() == 1 &&
           pass_detail::const_scalar(m, info, v, &val) && val != 0.0;
  };
  const int64_t n = m.type(eta).size();
  if (n == 1) {
    if (cop.kind != OpKind::Cmp ||
        ((CmpOp)cop.sub != CmpOp::Lt && (CmpOp)cop.sub != CmpOp::Le) ||
        cop.n_in != 2 || !is_finite_const(m.in(cop, 1)))
      return false;
    if (out_strict) *out_strict = ((CmpOp)cop.sub == CmpOp::Lt);
    const OpId aid = info.def(m.in(cop, 0));
    if (!aid.valid()) return false;
    const Op aop = m.op(aid);
    return aop.kind == OpKind::Unary && (UnaryOp)aop.sub == UnaryOp::Fabs &&
           aop.n_in == 1 && m.in(aop, 0) == eta;
  }
  if (cop.kind != OpKind::For || cop.n_regions != 1 || cop.n_in != 3 ||
      cop.n_out != 1)
    return false;
  int64_t lo = 0, hi = -1;
  if (!is_i32_const(m.in(cop, 0), &lo) || !is_i32_const(m.in(cop, 1), &hi) ||
      lo != 0 || hi != n - 1 || !is_i1_const_true(m.in(cop, 2)))
    return false;
  const Region& body = m.region(cop.region_id(0));
  if (body.args.size() != 2 || body.ops.empty()) return false;
  const ValueId iv = body.args[0];
  const ValueId acc = body.args[1];
  const Op yop = m.op(body.ops.back());
  if (yop.kind != OpKind::Yield || yop.n_in != 1) return false;
  const OpId and_id = info.def(m.in(yop, 0));
  if (!and_id.valid()) return false;
  const Op and_op = m.op(and_id);
  if (and_op.kind != OpKind::Binary || (BinaryOp)and_op.sub != BinaryOp::And ||
      and_op.n_in != 2)
    return false;
  ValueId ok_v{};
  if (m.in(and_op, 0) == acc)
    ok_v = m.in(and_op, 1);
  else if (m.in(and_op, 1) == acc)
    ok_v = m.in(and_op, 0);
  else
    return false;
  const OpId cmp_id = info.def(ok_v);
  if (!cmp_id.valid()) return false;
  const Op cmp_op = m.op(cmp_id);
  if (cmp_op.kind != OpKind::Cmp ||
      ((CmpOp)cmp_op.sub != CmpOp::Lt && (CmpOp)cmp_op.sub != CmpOp::Le) ||
      cmp_op.n_in != 2 || !is_finite_const(m.in(cmp_op, 1)))
    return false;
  if (out_strict) *out_strict = ((CmpOp)cmp_op.sub == CmpOp::Lt);
  const OpId fabs_id = info.def(m.in(cmp_op, 0));
  if (!fabs_id.valid()) return false;
  const Op fabs_op = m.op(fabs_id);
  if (fabs_op.kind != OpKind::Unary || (UnaryOp)fabs_op.sub != UnaryOp::Fabs ||
      fabs_op.n_in != 1)
    return false;
  const OpId ext_id = info.def(m.in(fabs_op, 0));
  if (!ext_id.valid()) return false;
  const Op ext_op = m.op(ext_id);
  return ext_op.kind == OpKind::Extract && ext_op.n_in == 2 &&
         m.in(ext_op, 0) == eta && m.in(ext_op, 1) == iv;
}

// Rewrites the hot `then` branch of a finite-guarded
// `binomial_lpmf(y | 1, inv_logit(eta))` diamond from
// OP_BINOMIAL_LOGIT_LPMF(y | 1, eta) to OP_BERNOULLI_LOGIT_LPMF(y | eta),
// dropping lchoose(1, y) and reusing the Bernoulli-logit specialization.
int rewrite_guarded_binomial_one_to_bernoulli_logit(Module& m,
                                                    uint32_t fn_idx) {
  const pass_detail::FnInfo info =
      pass_detail::analyze(m, fn_idx, /*activity=*/false);
  int rewritten = 0;
  auto sink_target_add = [&](RegionId r, size_t if_idx, OpId if_oi,
                             const Op& if_op) {
    const ValueId out = m.out(if_op, 0);
    if (info.n_uses(out) != 1 || info.users[out.v].empty()) return false;
    const OpId ta_oi = info.users[out.v][0].first;
    const Op ta_op = m.op(ta_oi);
    if (ta_op.kind != OpKind::TargetAdd || ta_op.n_in != 1 ||
        m.in(ta_op, 0) != out)
      return false;
    auto& ops = m.region(r).ops;
    size_t ta_idx = ops.size();
    for (size_t j = if_idx + 1; j < ops.size(); ++j) {
      if (ops[j] == ta_oi) {
        ta_idx = j;
        break;
      }
      const Op mid = m.op(ops[j]);
      if (mid.n_regions > 0 || op_is_pinned(mid)) return false;
    }
    if (ta_idx == ops.size()) return false;
    const RegionId then_r = if_op.region_id(0);
    const RegionId else_r = if_op.region_id(1);
    const Op ty = m.op(m.region(then_r).ops.back());
    const Op ey = m.op(m.region(else_r).ops.back());
    if (ty.kind != OpKind::Yield || ty.n_in != 1 || ey.kind != OpKind::Yield ||
        ey.n_in != 1)
      return false;
    const ValueId tv = m.in(ty, 0);
    const ValueId ev = m.in(ey, 0);
    Builder b(m);
    m.region(then_r).ops.pop_back();
    b.set_region(then_r);
    b.target_add(tv);
    b.emit(OpKind::Yield, 0, {}, {});
    m.region(else_r).ops.pop_back();
    b.set_region(else_r);
    b.target_add(ev);
    b.emit(OpKind::Yield, 0, {}, {});
    Op new_if = if_op;
    new_if.n_out = 0;
    m.replace_op(if_oi, new_if);
    ops.erase(ops.begin() + (ptrdiff_t)ta_idx);
    return true;
  };
  auto walk = [&](auto&& self, RegionId r) -> void {
    const vector<OpId> snapshot = m.region(r).ops;
    for (size_t i = 0; i < snapshot.size(); ++i) {
      const OpId oi = snapshot[i];
      const Op if_op = m.op(oi);
      if (if_op.kind != OpKind::If || if_op.n_regions != 2) {
        for (int k = 0; k < if_op.n_regions; ++k)
          self(self, if_op.region_id(k));
        continue;
      }
      if (if_op.n_out != 1 || if_op.n_in != 1) {
        for (int k = 0; k < if_op.n_regions; ++k)
          self(self, if_op.region_id(k));
        continue;
      }
      const auto& t_ops = m.region(if_op.region_id(0)).ops;
      const auto& e_ops = m.region(if_op.region_id(1)).ops;
      if (t_ops.size() != 2 || e_ops.size() < 2 ||
          m.op(t_ops[1]).kind != OpKind::Yield ||
          m.op(e_ops.back()).kind != OpKind::Yield) {
        for (int k = 0; k < if_op.n_regions; ++k)
          self(self, if_op.region_id(k));
        continue;
      }
      const Op t_call = m.op(t_ops[0]);
      const Op e_call = m.op(e_ops[e_ops.size() - 2]);
      if (t_call.kind != OpKind::CallKernel ||
          (KernelCall)t_call.sub != KernelCall::Forward ||
          (t_call.flags & kEffect) != 0 || t_call.n_in != 1 ||
          t_call.n_out != 1 || t_call.n_regions != 0 ||
          e_call.kind != OpKind::CallKernel ||
          (KernelCall)e_call.sub != KernelCall::Forward || e_call.n_in != 1 ||
          e_call.n_out != 1 || e_call.n_regions != 0)
        continue;
      const KernelSite t_site = m.site(t_call.site_id());
      const KernelSite e_site = m.site(e_call.site_id());
      if (t_site.opcode != OP_BINOMIAL_LOGIT_LPMF ||
          e_site.opcode != OP_BINOMIAL_LPMF || t_site.udata != nullptr ||
          e_site.udata != nullptr || t_site.stateful ||
          t_site.make_state != nullptr || t_site.variant != e_site.variant ||
          t_site.idata != e_site.idata)
        continue;
      const ValueId eta = m.in(t_call, 0);
      const OpId inv_id = info.def(m.in(e_call, 0));
      if (!inv_id.valid()) continue;
      const Op inv_op = m.op(inv_id);
      if (inv_op.kind != OpKind::Unary ||
          (UnaryOp)inv_op.sub != UnaryOp::InvLogit || inv_op.n_in != 1 ||
          m.in(inv_op, 0) != eta)
        continue;
      double bound = 0.0;
      bool strict = false;
      const ValueId old_cond = m.in(if_op, 0);
      if (!cond_proves_vec_abs_bounded(m, info, old_cond, eta, &bound, &strict))
        continue;
      IntGroups groups;
      if (!try_int_groups(t_site.idata.data(), (int64_t)t_site.idata.size(), 2,
                          &groups))
        continue;
      const int64_t eta_len = m.type(eta).size();
      if (groups.group[0].count <= 0 || !is_all_ones_group(groups.group[1]))
        continue;
      if (!groups.group[0].scalar && !groups.group[1].scalar &&
          groups.group[0].count != groups.group[1].count)
        continue;
      if (!groups.group[0].scalar && groups.group[0].count != eta_len) continue;
      if (!groups.group[1].scalar && groups.group[1].count != eta_len) continue;
      std::vector<int32_t> bern_idata(
          groups.group[0].values,
          groups.group[0].values + groups.group[0].count);
      KernelSite bern_ks;
      if (!bind_kernel_site(OP_BERNOULLI_LOGIT_LPMF, t_site.variant, {eta_len},
                            1, bern_idata, nullptr, &bern_ks))
        continue;
      bern_ks.adjoint_mask = t_site.adjoint_mask;
      const uint32_t new_site = static_cast<uint32_t>(m.sites.size());
      const bool may_throw = bern_ks.may_throw;
      m.sites.push_back(std::move(bern_ks));
      Op w = t_call;
      w.aux = new_site;
      if (may_throw)
        w.flags |= kMayThrow;
      else
        w.flags &= (uint8_t)~kMayThrow;
      m.replace_op(t_ops[0], w);
      const auto find_if_pos = [&]() {
        const auto& ops = m.region(r).ops;
        return std::find(ops.begin(), ops.end(), oi);
      };
      if (const auto pos = find_if_pos(); pos != m.region(r).ops.end()) {
        Op cur_if = if_op;
        if (eta_len >= 16 && eta_len <= std::numeric_limits<int32_t>::max() &&
            info.n_uses(old_cond) == 1) {
          // Replace the Elem::I1 `And` reduction (which blocks fast loop
          // lowering) with an Elem::I32 violation count (`bad += !(fabs <=
          // B)`).
          const size_t insert_at =
              static_cast<size_t>(pos - m.region(r).ops.begin());
          const size_t before_ops = m.region(r).ops.size();
          Builder cb(m);
          cb.set_region(r);
          const ValueId c_zero = cb.constant_i32(0);
          const ValueId c_one = cb.constant_i32(1);
          const ValueId c_hi = cb.constant_i32((int32_t)(eta_len - 1));
          const ValueId c_bound = cb.constant(bound);
          const ValueId bad = cb.for_loop(
              c_zero, c_hi, {c_zero},
              [&](ValueId iv, const std::vector<ValueId>& acc) {
                const ValueId elem =
                    cb.emit1(OpKind::Extract, 0, {eta, iv}, Type::scalar());
                const ValueId av = cb.unary(UnaryOp::Fabs, elem);
                const ValueId in_range =
                    cb.cmp(strict ? CmpOp::Lt : CmpOp::Le, av, c_bound);
                const ValueId inc = cb.select(in_range, c_zero, c_one);
                const ValueId nxt = cb.binary(BinaryOp::Add, acc[0], inc);
                return std::vector<ValueId>{nxt};
              })[0];
          const ValueId new_cond = cb.cmp(CmpOp::Eq, bad, c_zero);
          // Re-fetch after cb.for_loop(), which may reallocate m.regions.
          auto& ops = m.region(r).ops;
          const size_t added = ops.size() - before_ops;
          std::vector<OpId> emitted(ops.end() - (ptrdiff_t)added, ops.end());
          ops.resize(before_ops);
          ops.insert(ops.begin() + (ptrdiff_t)insert_at, emitted.begin(),
                     emitted.end());
          m.operands[m.op(oi).first_in] = new_cond;
          cur_if = m.op(oi);
        }
        const auto pos2 = find_if_pos();
        if (pos2 != m.region(r).ops.end())
          sink_target_add(r,
                          static_cast<size_t>(pos2 - m.region(r).ops.begin()),
                          oi, cur_if);
      }
      ++rewritten;
    }
  };
  walk(walk, m.functions[fn_idx].body);
  return rewritten;
}

}  // namespace

int pass_inline_stdlib_densities(Module& m, uint32_t fn_idx,
                                 const PassOptions& opt, PassStats* stats) {
  if (is_post_ad_role(m.functions.at(fn_idx).role)) return 0;
  rewrite_guarded_binomial_one_to_bernoulli_logit(m, fn_idx);
  // Most programs (and every program that finish_program sees after the
  // model pipeline) have no density call: skip the analysis.
  bool any_density_call = false;
  walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    any_density_call =
        any_density_call || (op.kind == OpKind::CallKernel &&
                             density_call_of(m.site(op.site_id())).opcode != 0);
  });
  if (!any_density_call) return 0;

  std::vector<uint8_t> act_flags;
  std::vector<uint32_t> use_counts;
  std::vector<OpId> single_user;
  pass_detail_analyze_for_stdlib_inline(m, fn_idx, &act_flags, &use_counts,
                                        &single_user);
  auto is_active = [&](ValueId v) -> bool {
    return v.v < act_flags.size() && act_flags[v.v] != 0;
  };
  const StageMap stage(m, fn_idx);

  // The shape of a stdlib density call: n elements (1 for a scalar call),
  // elementwise (a vector of n values) or summed, or empty (a container of
  // length 0). ok is false for an op that is not such a call, or one whose
  // shape no emitter below takes; pass_inline_stdlib_densities' caller
  // refuses a program in which one stays (inline_stdlib_densities_complete).
  struct CallShape {
    bool ok = false;
    int64_t n = 1;
    bool elementwise = false;
    bool empty = false;
  };
  // A call that nothing reads (kKeepUnread) inlines too.
  auto classify = [&](const Op& op) -> CallShape {
    CallShape no;
    if (op.kind != OpKind::CallKernel ||
        (KernelCall)op.sub != KernelCall::Forward ||
        (op.flags & kEffect) != 0 || op.n_out != 1 || op.n_regions != 0)
      return no;
    // No density site is stateful.
    const KernelSite& site = m.site(op.site_id());
    if (site.stateful || site.make_state != nullptr) return no;
    const DensityCallOf dc = density_call_of(site);
    if (dc.opcode == 0) return no;
    const uint16_t opcode = dc.opcode;
    const int n_int = stdlib_density_n_int(opcode);
    const DensityMode mode = dc.mode;
    const Type& out_t = m.type(m.out(op, 0));
    if (out_t.elem != Elem::F64) return no;
    CallShape s;
    s.elementwise = mode.elementwise;
    if (!s.elementwise && out_t.size() != 1) return no;
    // Every container has the call's length; a length of 1 is a scalar.
    int64_t N = s.elementwise ? out_t.size() : 1;
    const auto take = [&](int64_t L) {
      if (L == 0) s.empty = true;
      if (L <= 1) return true;
      if (N == 1) N = L;
      return N == L;
    };
    int first_real = 0;
    if (dc.ints) {
      // Each integer argument reads its values from input 0.
      if ((int)dc.ints->arguments.size() != n_int + op.n_in - 1) return no;
      for (int k = 0; k < (int)dc.ints->arguments.size(); ++k)
        if (dc.ints->arguments[(size_t)k].integer != (k < n_int)) return no;
      for (int k = 0; k < n_int; ++k)
        if (!take(dc.ints->arguments[(size_t)k].len)) return no;
      // A planned call packs each integer argument (scalar or 1D array) into
      // input 0. Its slots write each packed integer into idata any number of
      // times: once per element of a vector argument that the outcome
      // broadcasts over, or never when that vector is empty. The inlined form
      // reads the integers from input 0 itself and broadcasts them as the
      // density does, so only the packed length and slots' sources need
      // checking.
      if (dc.ints->planned()) {
        int64_t total_ints = 0;
        for (int k = 0; k < n_int; ++k)
          total_ints += dc.ints->arguments[(size_t)k].len;
        const Type& it0 = m.type(m.in(op, 0));
        if (it0.elem != Elem::F64 || it0.size() != total_ints) return no;
        for (const auto& slot : dc.ints->slots)
          if (slot.second < 0 || slot.second >= total_ints) return no;
      }
      first_real = 1;
    } else if (n_int == 1) {
      if (!take((int64_t)site.idata.size())) return no;
    } else if (n_int == 2) {
      IntGroups groups;
      if (!try_int_groups(site.idata.data(), (int64_t)site.idata.size(), 2,
                          &groups))
        return no;
      // Two containers (a container of one too) of different sizes: Stan
      // Math's size check rejects the call, as the lowering does before it
      // makes one.
      if (!groups.group[0].scalar && !groups.group[1].scalar &&
          groups.group[0].count != groups.group[1].count)
        return no;
      for (int g = 0; g < 2; ++g)
        if (!take(groups.group[g].count)) return no;
    } else if (n_int > 2) {
      return no;
    }
    for (int k = first_real; k < op.n_in; ++k) {
      const ValueId in_v = m.in(op, k);
      const Type& it = m.type(in_v);
      if (it.elem != Elem::F64) return no;
      if (!take(it.size())) return no;
      // An active argument that the site gives no adjoint, or that the
      // variant marks inactive (so a kernel would drop its partial): the
      // inlined ops would pass it one. The lowering never makes such a call.
      if (is_active(in_v) && (((site.adjoint_mask >> k) & 1u) == 0 ||
                              !mode.is_active(k - first_real)))
        return no;
    }
    if (s.elementwise) {
      if (s.empty || out_t.size() <= 0 || out_t.size() > N) return no;
      s.n = out_t.size();
    } else {
      s.n = N;
    }
    s.ok = true;
    return s;
  };

  Builder b(m);
  int n_inlined = 0;
  auto rewrite = [&](auto&& self, RegionId r) -> void {
    const vector<OpId> orig_ops = m.region(r).ops;
    // A summed vectorized call whose only use is a TargetAdd that follows it
    // with no effect between: the loop adds to the target itself. Maps the
    // call's index in `orig_ops` to the TargetAdd's.
    std::unordered_map<size_t, size_t> vec_ta_of;
    std::unordered_set<size_t> consumed_ta;
    for (size_t i = 0; i < orig_ops.size(); ++i) {
      const Op op = m.op(orig_ops[i]);
      if (op.n_regions > 0) continue;
      const CallShape shape = classify(op);
      if (!shape.ok || shape.empty || shape.elementwise || shape.n <= 1)
        continue;
      const ValueId old_out = m.out(op, 0);
      if (old_out.v >= use_counts.size() || use_counts[old_out.v] != 1 ||
          old_out.v >= single_user.size() || !single_user[old_out.v].valid())
        continue;
      const OpId ta_oi = single_user[old_out.v];
      const Op ta_op = m.op(ta_oi);
      if (ta_op.kind != OpKind::TargetAdd || ta_op.n_in != 1 ||
          m.in(ta_op, 0) != old_out)
        continue;
      size_t ta_idx = orig_ops.size();
      bool barrier = false;
      for (size_t j = i + 1; j < orig_ops.size(); ++j) {
        if (orig_ops[j] == ta_oi) {
          ta_idx = j;
          break;
        }
        const Op mid = m.op(orig_ops[j]);
        if (mid.n_regions > 0 || op_is_pinned(mid)) {
          barrier = true;
          break;
        }
      }
      if (!barrier && ta_idx < orig_ops.size()) {
        vec_ta_of.emplace(i, ta_idx);
        consumed_ta.insert(ta_idx);
      }
    }

    m.region(r).ops.clear();
    for (size_t i = 0; i < orig_ops.size(); ++i) {
      if (consumed_ta.count(i)) continue;
      const OpId oi = orig_ops[i];
      const Op op = m.op(oi);
      if (op.n_regions > 0) {
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
        m.region(r).ops.push_back(oi);
        continue;
      }
      const CallShape shape = classify(op);
      if (!shape.ok) {
        m.region(r).ops.push_back(oi);
        continue;
      }
      const KernelSite site = m.site(op.site_id());
      const vector<ValueId> ins = ins_of(m, op);
      const ValueId old_out = m.out(op, 0);
      b.set_region(r);
      const DensityCallOf dc = density_call_of(site);
      const uint16_t opcode = dc.opcode;
      const DensityMode mode = dc.mode;
      vector<ValueId> full_args;
      uint8_t full_active = mode.active;
      uint32_t data_mask = 0u;
      if (dc.ints) {
        const int n_int = stdlib_density_n_int(opcode);
        full_active = (uint8_t)(mode.active << n_int);
        const bool int_is_data = stage.of(ins[0]).kind != Stage::Gradient;
        for (int j = 0; j < n_int; ++j) {
          const RuntimeIntDensity::Argument& a = dc.ints->arguments[(size_t)j];
          ValueId v = ins[0];
          if (a.len != 1)
            v = b.gather_run(ins[0], b.constant_i32((int32_t)a.offset),
                             (int32_t)a.len);
          else if (m.type(ins[0]).rank != 0)
            v = b.emit1(OpKind::Extract, 0,
                        {ins[0], b.constant_i32((int32_t)a.offset)},
                        Type::scalar(Elem::F64));
          full_args.push_back(b.cast(CastOp::ToI32, v));
          if (int_is_data) data_mask |= 1u << j;
        }
        for (size_t k = 1; k < ins.size(); ++k) {
          if (stage.of(ins[k]).kind != Stage::Gradient)
            data_mask |= 1u << (n_int + (int)(k - 1));
          full_args.push_back(ins[k]);
        }
      } else {
        const int n_int = stdlib_density_n_int(site.opcode);
        full_active = (uint8_t)(mode.active << n_int);
        const auto int_arg = [&](const int32_t* v, int64_t count) {
          full_args.push_back(
              count == 1 ? b.constant_i32(v[0])
                         : b.constant_ivec(std::vector<int32_t>(v, v + count)));
        };
        if (n_int == 1) {
          int_arg(site.idata.data(), (int64_t)site.idata.size());
          data_mask |= 1u;
        } else if (n_int == 2) {
          const IntGroups groups =
              int_groups(site.idata.data(), (int64_t)site.idata.size(), 2);
          for (int g = 0; g < 2; ++g) {
            int_arg(groups.group[g].values, groups.group[g].count);
            data_mask |= 1u << g;
          }
        }
        for (size_t k = 0; k < ins.size(); ++k) {
          if (stage.of(ins[k]).kind != Stage::Gradient)
            data_mask |= 1u << (n_int + (int)k);
          full_args.push_back(ins[k]);
        }
      }
      const StdlibDensity& d = *stdlib_density(opcode);
      const auto vit = vec_ta_of.find(i);
      ValueId res{};
      if (shape.empty) {
        res = emit_mir_density_empty(d, b, fn_idx, full_args, full_active,
                                     mode.propto);
      } else if (shape.elementwise) {
        res = emit_mir_density_elementwise(d, b, fn_idx, full_args, shape.n,
                                           full_active, mode.propto);
      } else if (shape.n == 1) {
        res =
            emit_mir_density(d, b, fn_idx, full_args, full_active, mode.propto);
      } else if (vit != vec_ta_of.end()) {
        const Op ta_op = m.op(orig_ops[vit->second]);
        emit_mir_density_vec(
            d, b, fn_idx, full_args, shape.n, full_active, mode.propto, true,
            (uint8_t)((ta_op.flags & ~kEffect) | kCompensated), data_mask);
      } else {
        res =
            emit_mir_density_vec(d, b, fn_idx, full_args, shape.n, full_active,
                                 mode.propto, false, 0u, data_mask);
      }
      // An unread call keeps its terms, as mark_unread_ops kept the kernel
      // call: Stan Math's reverse sweep runs their partials with a zero
      // adjoint, which gives NaN where a partial is infinite.
      if (res.valid())
        b.emit(OpKind::Copy, 0, {res}, {old_out}, 0, 0,
               (op.flags & kKeepUnread) ? (uint8_t)(kKeepUnread | kMayThrow)
                                        : (uint8_t)0);
      ++n_inlined;
    }
  };
  rewrite(rewrite, m.functions[fn_idx].body);
  // The densities have no kernel: a call that no emitter took cannot run.
  walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::CallKernel) return;
    const KernelSite& site = m.site(op.site_id());
    const uint16_t opcode = density_call_of(site).opcode;
    if (opcode == 0) return;
    std::string lens;
    for (int k = 0; k < op.n_in; ++k)
      lens += (k ? "," : "") + std::to_string(len(m, m.in(op, k)));
    throw std::logic_error(
        std::string("pass_inline_stdlib_densities: a call of ") +
        opcode_name(opcode) + " (variant " + std::to_string(site.variant) +
        ", inputs of length " + lens + ") has no inlined form");
  });

  if (n_inlined == 0) return 0;

  PassStats local;
  PassStats* st = stats ? stats : &local;
  st->stdlib_inlined += n_inlined;
  // A value that a density's terms share (log(lambda) in pareto_type_2) gets
  // one pullback with the summed seed, where two could each overflow.
  for (int round = 0; round < 2; ++round) {
    st->branches_folded += pass_detail_ifs_to_selects(m, fn_idx);
    if (opt.const_fold || opt.licm)
      pass_const_fold_and_licm(m, fn_idx, opt, st);
    if (opt.dce) pass_dce_and_cleanup(m, fn_idx, st);
    if (opt.cse) pass_cse(m, fn_idx, opt, st);
  }
  if (opt.dce) pass_dce_and_cleanup(m, fn_idx, st);
  if (pass_detail_hoist_check_loops_to_leaf_guards(m, fn_idx, st) > 0 &&
      opt.dce)
    pass_dce_and_cleanup(m, fn_idx, st);
  pass_detail_mark_block_loops(m, fn_idx);
  assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                        "inline_stdlib_densities");
  return n_inlined;
}

void emit_speculative_checked_block_loop(
    Builder& b, const SpeculativeCheckedLoopSpec& spec) {
  auto const_i1 = [&](bool v) -> ValueId {
    const uint32_t at = (uint32_t)b.module().pool.size();
    b.module().pool.push_back(v ? 1.0 : 0.0);
    Type t = Type::scalar(Elem::I1);
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, at);
  };
  auto to_i1 = [&](ValueId v) -> ValueId {
    if (b.module().type(v).elem == Elem::I1) return v;
    return b.cast(CastOp::ToI1, v);
  };

  auto mark_if_block_ok = [&](OpId loop_oi) {
    const Op loop = b.module().op(loop_oi);
    bool block_ok = loop.kind == OpKind::For && loop.n_out == 0 &&
                    loop.n_regions == 1 &&
                    b.module().region(loop, 0).args.size() == 1;
    if (block_ok) {
      walk_region(b.module(), loop.region_id(0), [&](OpId oi, RegionId) {
        const Op op = b.module().op(oi);
        if (is_loop(op.kind) || op.kind == OpKind::Print ||
            op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
            (op.kind == OpKind::CallKernel && stateful_kernel(b.module(), op)))
          block_ok = false;
        for (int k = 0; k < op.n_out; ++k)
          block_ok = block_ok && len(b.module(), b.module().out(op, k)) == 1;
      });
    }
    if (block_ok) b.module().or_op_law(loop_oi, kForBlock);
  };

  // Loop 2:
  //  - Direct TargetAdd mode (`spec.out_value == nullptr`): n_out == 0
  //    kForBlock / kForChunkReduce eligible loop emitting TargetAdd directly.
  //  - Value-returning mode (`spec.out_value != nullptr`): n_out == 2
  //    compensated Knuth TwoSum accumulator For(lo, hi, {0.0, 0.0}) loop
  //    yielding {s, comp + Select(|s| < +inf, e, 0.0)}, returning
  //    final_sum + final_comp.
  // Activity propagates naturally via compute_activity (never set kStaticVar
  // on a Const value).
  auto emit_body_loop = [&]() {
    if (spec.out_value != nullptr) {
      if (!spec.emit_body) {
        *spec.out_value = b.constant(spec.product ? 1.0 : 0.0);
        return;
      }
      if (spec.product) {
        ValueId carried_p{}, yielded_p{};
        const std::vector<ValueId> outs = b.for_loop(
            spec.lo, spec.hi, {b.constant(1.0)},
            [&](ValueId iv,
                const std::vector<ValueId>& carried) -> std::vector<ValueId> {
              carried_p = carried[0];
              yielded_p =
                  b.binary(BinaryOp::Mul, carried[0], spec.emit_body(b, iv));
              return {yielded_p};
            });
        const uint8_t var_flag =
            (uint8_t)(b.module().type(yielded_p).flags & kStaticVar);
        b.module().types[carried_p.v].flags = var_flag;
        b.module().types[outs[0].v].flags = var_flag;
        *spec.out_value = outs[0];
        return;
      }
      ValueId sum_carried{};
      ValueId comp_carried{};
      ValueId yielded_s{};
      std::vector<ValueId> outs = b.for_loop(
          spec.lo, spec.hi, {b.constant(0.0), b.constant(0.0)},
          [&](ValueId iv,
              const std::vector<ValueId>& carried) -> std::vector<ValueId> {
            sum_carried = carried[0];
            comp_carried = carried[1];
            const ValueId term = spec.emit_body(b, iv);
            const auto [ns, nc] =
                pass_detail_emit_twosum_step(b, carried[0], carried[1], term);
            yielded_s = ns;
            return {ns, nc};
          });
      const uint8_t var_flag =
          (uint8_t)(b.module().type(yielded_s).flags & kStaticVar);
      b.module().types[sum_carried.v].flags = var_flag;
      b.module().types[comp_carried.v].flags = var_flag;
      b.module().types[outs[0].v].flags = var_flag;
      b.module().types[outs[1].v].flags = var_flag;
      *spec.out_value = b.binary(BinaryOp::Add, outs[0], outs[1]);
      return;
    }
    if (!spec.emit_body) return;
    b.for_loop(
        spec.lo, spec.hi, {},
        [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
          const ValueId term = spec.emit_body(b, iv);
          b.emit(OpKind::TargetAdd, 0, {term}, {}, 0, 0,
                 (uint8_t)(kEffect | spec.target_add_flags));
          return {};
        });
    mark_if_block_ok(b.module().region(b.current_region()).ops.back());
  };

  const bool has_checks = !spec.checks.empty();
  const bool has_oos = static_cast<bool>(spec.is_outside_support);
  if (!has_checks && !has_oos) {
    emit_body_loop();
    return;
  }

  // Emit argument checks in exact Stan argument order (arg0[lo..hi], then
  // arg1[lo..hi], ...) BEFORE any_oos and BEFORE Loop 2 (so frame.lp is 100%
  // untouched on reject, and any_bad always rejects before any_oos returns
  // -inf):
  //  - scalar checks: O(1) inline If(bad) { Reject }.
  //  - pure-Data vector checks: dedicated pure-Data For(lo, hi) Or-reduction
  //    folded to Const(false) at prep time by LoopDataHoistAndSpec (0 runtime
  //    cost); on invalid data, cold reject loop throws exact Stan error.
  //  - runtime vector checks: n_out == 0 kForBlock SIMD check loop with
  //    is_reject_only If(bad_i) { Reject } lowered as register-fused F64X2 SIMD
  //    with exact lane-order replay on failure.
  for (const auto& chk : spec.checks) {
    if (chk.is_scalar) {
      if (chk.emit_inline_check) {
        chk.emit_inline_check(b, spec.lo);
      } else {
        const ValueId bad_k = to_i1(chk.is_bad(b, spec.lo));
        b.if_else(
            bad_k,
            [&]() -> std::vector<ValueId> {
              chk.reject_at(b, spec.lo);
              return {};
            },
            [&]() -> std::vector<ValueId> { return {}; });
      }
    } else if (chk.is_data) {
      std::vector<ValueId> douts = b.for_loop(
          spec.lo, spec.hi, {const_i1(false)},
          [&](ValueId iv,
              const std::vector<ValueId>& carried) -> std::vector<ValueId> {
            return {
                b.binary(BinaryOp::Or, carried[0], to_i1(chk.is_bad(b, iv)))};
          });
      b.if_else(
          douts[0],
          [&]() -> std::vector<ValueId> {
            b.for_loop(
                spec.lo, spec.hi, {},
                [&](ValueId iv,
                    const std::vector<ValueId>&) -> std::vector<ValueId> {
                  const ValueId bad_k = to_i1(chk.is_bad(b, iv));
                  b.if_else(
                      bad_k,
                      [&]() -> std::vector<ValueId> {
                        chk.reject_at(b, iv);
                        return {};
                      },
                      [&]() -> std::vector<ValueId> { return {}; });
                  return {};
                });
            return {};
          },
          [&]() -> std::vector<ValueId> { return {}; });
    } else {
      b.for_loop(
          spec.lo, spec.hi, {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            if (chk.emit_inline_check) {
              chk.emit_inline_check(b, iv);
            } else {
              const ValueId bad_i = to_i1(chk.is_bad(b, iv));
              b.if_else(
                  bad_i,
                  [&]() -> std::vector<ValueId> {
                    chk.reject_at(b, iv);
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              // Hoist pure integer operand setup (e.g. lane1 = iv + 1) out of
              // the Reject arm so the If arm is 100% is_reject_only for SIMD.
              Module& m = b.module();
              const RegionId body_r = b.current_region();
              const OpId if_oi = m.region(body_r).ops.back();
              const Op if_op = m.op(if_oi);
              if (if_op.kind == OpKind::If && if_op.n_out == 0 &&
                  if_op.n_regions == 2) {
                const RegionId rt = if_op.region_id(0);
                std::vector<OpId> hoisted;
                std::vector<OpId> kept;
                bool can_hoist = true;
                for (OpId oi : m.region(rt).ops) {
                  const Op op = m.op(oi);
                  if (op.kind == OpKind::Reject || op.kind == OpKind::Yield) {
                    kept.push_back(oi);
                  } else if (op.kind == OpKind::Const ||
                             (op.kind == OpKind::Binary && !op_is_pinned(op) &&
                              ((BinaryOp)op.sub == BinaryOp::IAdd ||
                               (BinaryOp)op.sub == BinaryOp::ISub ||
                               (BinaryOp)op.sub == BinaryOp::IMul))) {
                    hoisted.push_back(oi);
                  } else {
                    can_hoist = false;
                    break;
                  }
                }
                if (can_hoist && !hoisted.empty()) {
                  auto& bops = m.region(body_r).ops;
                  bops.pop_back();
                  for (OpId hoi : hoisted) bops.push_back(hoi);
                  bops.push_back(if_oi);
                  m.region(rt).ops = std::move(kept);
                }
              }
            }
            return {};
          });
      mark_if_block_ok(b.module().region(b.current_region()).ops.back());
    }
  }

  if (!has_oos) {
    emit_body_loop();
    return;
  }

  ValueId any_oos{};
  if (spec.oos_is_scalar) {
    any_oos = to_i1(spec.is_outside_support(b, spec.lo));
  } else {
    std::vector<ValueId> douts = b.for_loop(
        spec.lo, spec.hi, {const_i1(false)},
        [&](ValueId iv,
            const std::vector<ValueId>& carried) -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Or, carried[0],
                           to_i1(spec.is_outside_support(b, iv)))};
        });
    any_oos = douts[0];
  }

  // On any_oos, Loop 2 NEVER executes in forward OR backward (split or joint),
  // so singular lanes (e.g. log(0) -> 0/0) never receive a reverse sweep:
  // density adjoints stay exact 0.0 while other target contributions (priors)
  // preserve their gradients.
  if (spec.out_value != nullptr) {
    std::vector<ValueId> res = b.if_else(
        any_oos,
        [&]() -> std::vector<ValueId> {
          return {b.constant(-std::numeric_limits<double>::infinity())};
        },
        [&]() -> std::vector<ValueId> {
          emit_body_loop();
          return {*spec.out_value};
        });
    *spec.out_value = res[0];
  } else {
    b.if_else(
        any_oos,
        [&]() -> std::vector<ValueId> {
          b.target_add(b.constant(-std::numeric_limits<double>::infinity()));
          return {};
        },
        [&]() -> std::vector<ValueId> {
          emit_body_loop();
          return {};
        });
  }
}

}  // namespace ir
}  // namespace stanli
