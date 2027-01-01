// The C++ JIT's lowering of scalar ops, short vectors, index checks,
// adjoints, the f64 tape and kernel calls (see jit_veclift_emit.hpp). Each
// lowering computes the interpreter's operations in the interpreter's
// order; anything it does not take (false, nothing emitted) runs through
// the interpreter op by op.
#include "jit_veclift.hpp"
// A build without the JIT (jit_veclift.hpp: STANLI_CPPJIT_FRONTEND) compiles
// this file to nothing.
#ifdef STANLI_CPPJIT_FRONTEND
#include "jit_veclift_emit.hpp"
#include "jit_veclift_pullbacks.hpp"
#include "stanlir_vm_vec.hpp"

#include <stanli/adjoint_rules.hpp>
#include <stanli/block_math_prim.hpp>
#include <stanli/block_math_special.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/jit_blas.hpp>
#include <stanli/kernel_call.hpp>
#include <stanli/stanlir_semantics.hpp>

#include <veclift/blas.hpp>
#include <veclift/math.hpp>

#include "jit_veclift_small_linalg.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

namespace stanli {
namespace ir {
namespace cppjit {

using mj::Cond;
using mj::Type;
using mj::Value;
using Sig = mj::Sig;

namespace {
const Sig kSigUnary{Type::F64, {Type::F64}};
const Sig kSigBinary{Type::F64, {Type::F64, Type::F64}};
const Sig kSigTernary{Type::F64, {Type::F64, Type::F64, Type::F64}};
const Sig kSigFrameSlot{Type::I32, {Type::I64, Type::I64}, 0b11};
constexpr double kInf = std::numeric_limits<double>::infinity();

double cold_std_exp(double x) noexcept { return std::exp(x); }
double cold_std_log1p(double x) noexcept { return std::log1p(x); }
double cold_std_log(double x) noexcept { return std::log(x); }
double cold_std_expm1(double x) noexcept { return std::expm1(x); }
double cold_std_pow(double x, double y) noexcept { return std::pow(x, y); }
double cold_log_diff_exp(double a, double b) noexcept {
  return log_diff_exp_value(a, b);
}
double inv_cloglog_value_pure(double x) noexcept {
  return table_value_of<OP_INV_CLOGLOG>(x);
}
double inv_cloglog_delta_pure(double x, double seed) noexcept {
  return UnaryRule<OP_INV_CLOGLOG>::delta(x, 0.0, seed);
}

// Fast inline ordinal vector helpers reusing shared OrdinalDoubleOps and
// *_ops formulas from stanlir_semantics.hpp / adjoint_rules.hpp.
struct InlineLog1p {
  double operator()(double u) const noexcept {
    return ordinal_log1p_unit_signed_inline(u);
  }
};
struct InlineExpm1 {
  double operator()(double x) const noexcept {
    return block_math::expm1_scalar(x);
  }
};
using InlineOrdinalOps = OrdinalDoubleOps<InlineLog1p, InlineExpm1>;
template <bool Neg>
void vtable_log_inv_logit(const double* x, double* y, int64_t n) noexcept {
  InlineOrdinalOps ops;
  auto cold = [](double v) noexcept { return ordinal_log_inv_logit(v); };
  for (int64_t i = 0; i < n; ++i)
    y[i] = log_inv_logit_value_ops(ops, Neg ? -x[i] : x[i],
                                   block_math::kExpTabMaxAbs, cold);
}
template <bool Neg>
void vtable_log_inv_logit_adj(const double* y, const double* s, double* adj,
                              int64_t n, int32_t ow) noexcept {
  InlineOrdinalOps ops;
  for (int64_t i = 0; i < n; ++i) {
    const double d = s[i] * log_inv_logit_slope_ops(ops, y[i], Neg);
    adj[i] = ow ? (0.0 + d) : (adj[i] + d);
  }
}
void vtable_log1m_exp(const double* x, double* y, int64_t n) noexcept {
  InlineOrdinalOps ops;
  auto cold = [](double v) noexcept { return ordinal_log1m_exp(v); };
  for (int64_t i = 0; i < n; ++i)
    y[i] = log1m_exp_value_ops(ops, x[i], block_math::kExpTabMaxAbs, cold);
}
void vtable_log1m_exp_adj(const double* x, const double* s, double* adj,
                          int64_t n, int32_t ow) noexcept {
  InlineOrdinalOps ops;
  auto cold = [](double v, double sv) noexcept {
    return ordinal_log1m_exp_delta(v, sv);
  };
  for (int64_t i = 0; i < n; ++i) {
    const double d =
        log1m_exp_delta_ops(ops, x[i], s[i], block_math::kExpTabMaxAbs, cold);
    adj[i] = ow ? (0.0 + d) : (adj[i] + d);
  }
}
bool is_fast_table_op(uint32_t aux) noexcept {
  return aux == OP_LOG_INV_LOGIT || aux == OP_LOG1M_INV_LOGIT ||
         aux == OP_LOG1M_EXP;
}

template <typename BlockFn, typename ColdBlockFn, typename CfFn>
struct MjEmitBase {
  mj::Builder& b;
  BlockFn mk_block;
  ColdBlockFn mk_cold;
  CfFn mk_cf;
  Value constant(double c) const { return mk_cf(c); }
  Value add(Value a, Value c) const { return b.add(a, c); }
  Value sub(Value a, Value c) const { return b.sub(a, c); }
  Value neg(Value a) const { return b.neg(a); }
  Value div(Value a, Value c) const { return b.div(a, c); }
  template <typename ThenFn, typename ElseFn>
  Value branch_if(Value cond, mj::Block else_b, ThenFn&& then_fn,
                  ElseFn&& else_fn, bool then_first = false) const {
    const mj::Block then_b = mk_block({}), done = mk_block({Type::F64});
    b.br_cond(cond, then_b, {}, else_b, {});
    if (then_first) {
      b.set_block(then_b);
      b.br(done, {then_fn()});
      b.set_block(else_b);
      b.br(done, {else_fn()});
    } else {
      b.set_block(else_b);
      b.br(done, {else_fn()});
      b.set_block(then_b);
      b.br(done, {then_fn()});
    }
    b.set_block(done);
    return b.param(done, 0);
  }
};

template <typename BlockFn, typename ColdBlockFn, typename CfFn>
struct MjLogDiffExpOps : MjEmitBase<BlockFn, ColdBlockFn, CfFn> {
  using Base = MjEmitBase<BlockFn, ColdBlockFn, CfFn>;
  Value pure_u(const void* fn, Value a) const {
    return this->b.call(fn, kSigUnary, {a}, /*nomem=*/true);
  }
  Value exp(Value a) const { return pure_u((const void*)&cold_std_exp, a); }
  Value expm1(Value a) const { return pure_u((const void*)&cold_std_expm1, a); }
  Value log(Value a) const { return pure_u((const void*)&cold_std_log, a); }
  Value log1p(Value a) const { return pure_u((const void*)&cold_std_log1p, a); }
  template <typename HotFn, typename ColdFn>
  Value branch_hot(Value a, Value c, HotFn&& hot_fn, ColdFn&& cold_fn) const {
    const Value hot = this->b.band(
        this->b.cmp(Cond::Gt, a, c),
        this->b.band(this->b.cmp(Cond::Lt, a, this->mk_cf(kInf)),
                     this->b.cmp(Cond::Gt, c, this->mk_cf(-kInf))));
    return this->branch_if(hot, this->mk_cold(), std::forward<HotFn>(hot_fn),
                           std::forward<ColdFn>(cold_fn));
  }
  template <typename HiFn, typename LoFn>
  Value branch_gt_log_half(Value a, HiFn&& hi_fn, LoFn&& lo_fn) const {
    return this->branch_if(
        this->b.cmp(Cond::Gt, a, this->mk_cf(stan::math::LOG_HALF)),
        this->mk_block({}), std::forward<HiFn>(hi_fn),
        std::forward<LoFn>(lo_fn));
  }
};

template <typename BlockFn, typename ColdBlockFn, typename CfFn>
MjLogDiffExpOps<BlockFn, ColdBlockFn, CfFn> make_mj_lde_ops(mj::Builder& b,
                                                            BlockFn mk_block,
                                                            ColdBlockFn mk_cold,
                                                            CfFn mk_cf) {
  return {{b, mk_block, mk_cold, mk_cf}};
}

template <typename BlockFn, typename ColdBlockFn, typename CfFn, typename ExpFn,
          typename Log1pFn, typename Expm1Fn>
struct MjOrdinalOps : MjEmitBase<BlockFn, ColdBlockFn, CfFn> {
  ExpFn mk_exp;
  Log1pFn mk_log1p;
  Expm1Fn mk_expm1;
  Value abs(Value x) const { return this->b.abs(x); }
  Value exp(Value x) const { return mk_exp(x); }
  Value log1p(Value u) const { return mk_log1p(u); }
  Value expm1(Value x) const { return mk_expm1(x); }
  Value select_lt_zero(Value x, Value t, Value f) const {
    return this->b.select(this->b.cmp(Cond::Lt, x, this->mk_cf(0.0)), t, f);
  }
  template <typename HotFn, typename ColdFn>
  Value branch_le_max_abs(Value a, double max_abs, HotFn&& hot_fn,
                          ColdFn&& cold_fn) const {
    return this->branch_if(this->b.cmp(Cond::Le, a, this->mk_cf(max_abs)),
                           this->mk_cold(), hot_fn, cold_fn);
  }
  template <typename HotFn, typename ColdFn>
  Value branch_le_zero(Value y, HotFn&& hot_fn, ColdFn&& cold_fn) const {
    return this->branch_if(this->b.cmp(Cond::Le, y, this->mk_cf(0.0)),
                           this->mk_cold(), hot_fn, cold_fn);
  }
  template <typename TailFn, typename NormFn>
  Value branch_lt_cutoff(Value y, double cutoff, TailFn&& tail_fn,
                         NormFn&& norm_fn) const {
    return this->branch_if(this->b.cmp(Cond::Lt, y, this->mk_cf(cutoff)),
                           this->mk_block({}), tail_fn, norm_fn);
  }
};

template <typename BlockFn, typename ColdBlockFn, typename CfFn, typename ExpFn,
          typename Log1pFn, typename Expm1Fn>
MjOrdinalOps<BlockFn, ColdBlockFn, CfFn, ExpFn, Log1pFn, Expm1Fn>
make_mj_ordinal_ops(mj::Builder& b, BlockFn mk_block, ColdBlockFn mk_cold,
                    CfFn mk_cf, ExpFn mk_exp, Log1pFn mk_log1p,
                    Expm1Fn mk_expm1) {
  return {{b, mk_block, mk_cold, mk_cf}, mk_exp, mk_log1p, mk_expm1};
}

template <typename BlockFn, typename ColdBlockFn, typename CfFn, typename ExpFn>
struct MjLogisticOps : MjEmitBase<BlockFn, ColdBlockFn, CfFn> {
  ExpFn mk_exp;
  Value mul(Value a, Value c) const { return this->b.mul(a, c); }
  Value exp(Value a) const { return mk_exp(a); }
  template <typename ThenFn, typename ElseFn>
  Value branch_lt(Value v, double cutoff, ThenFn&& then_fn,
                  ElseFn&& else_fn) const {
    return this->branch_if(this->b.cmp(Cond::Lt, v, this->mk_cf(cutoff)),
                           this->mk_cold(), std::forward<ThenFn>(then_fn),
                           std::forward<ElseFn>(else_fn), /*then_first=*/true);
  }
  template <typename ThenFn, typename ElseFn>
  Value branch_gt(Value v, double cutoff, ThenFn&& then_fn,
                  ElseFn&& else_fn) const {
    return this->branch_if(this->b.cmp(Cond::Gt, v, this->mk_cf(cutoff)),
                           this->mk_cold(), std::forward<ThenFn>(then_fn),
                           std::forward<ElseFn>(else_fn), /*then_first=*/true);
  }
};

template <typename BlockFn, typename ColdBlockFn, typename CfFn, typename ExpFn>
MjLogisticOps<BlockFn, ColdBlockFn, CfFn, ExpFn> make_mj_logistic_ops(
    mj::Builder& b, BlockFn mk_block, ColdBlockFn mk_cold, CfFn mk_cf,
    ExpFn mk_exp) {
  return {{b, mk_block, mk_cold, mk_cf}, mk_exp};
}
}  // namespace

template <typename Fn>
void emit_in_cold(mj::Builder& b, mj::Block cold, bool ret_fail, Fn&& body) {
  const mj::Block cont = b.current();
  b.set_block(cold);
  body();
  if (ret_fail) b.ret(b.ci32(1));
  b.set_block(cont);
}

int64_t Emitter::elementwise_len(const Op& op) const {
  if (op.n_out != 1) return -1;
  const int64_t n = L(out(op));
  if (n < 1 || n > kMaxUnroll) return -1;
  for (int k = 0; k < op.n_in; ++k)
    if (L(in(op, k)) != 1 && L(in(op, k)) != n) return -1;
  return n;
}

bool Emitter::all_scalar(const Op& op) const {
  for (int k = 0; k < op.n_in; ++k)
    if (L(in(op, k)) != 1) return false;
  for (int k = 0; k < op.n_out; ++k)
    if (L(out(op, k)) != 1) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

namespace {
// Whether the VM's contracted_fma rounds once on this host.
bool vm_contracts() {
#if defined(__aarch64__) || defined(__FMA__)
  return true;
#elif defined(STANLI_INTERP_RUNTIME_FMA)
  static const bool has_fma = cpu_has_fma();
  return has_fma;
#else
  return false;
#endif
}
}  // namespace

Value Emitter::contracted(Value a, Value x, Value c) {
  if (vm_contracts()) return b().fma(a, x, c);
  return b().add(b().mul(a, x), c);
}

bool Emitter::explicit_fma_ok() const { return libm_fma_is_exact(); }

bool Emitter::lower(OpId oi, const Op& op, int depth) {
  if (op.n_out == 1 && !is_dyn(out(op)) && L(out(op)) == 0 &&
      (op.kind == OpKind::Const || op.kind == OpKind::Unary ||
       op.kind == OpKind::Binary || op.kind == OpKind::Ternary ||
       op.kind == OpKind::Cmp || op.kind == OpKind::Select ||
       op.kind == OpKind::Cast))
    return true;
  switch (op.kind) {
    case OpKind::Const: {
      if (op.n_out != 1 || L(out(op)) != 1) return false;
      put(out(op), 0, cf(m_.pool[op.aux]));
      return true;
    }
    case OpKind::Arg:
      return lower_arg(op);
    case OpKind::Unary:
      return lower_unary(op);
    case OpKind::Binary:
      return lower_binary(op);
    case OpKind::Ternary: {
      const int64_t n = elementwise_len(op);
      if (n < 0 || (TernaryOp)op.sub != TernaryOp::Fma) return false;
      const bool contracted = (op.aux & kFmaContracted) != 0;
      const bool use_hw_fma = !contracted && libm_fma_is_exact();
      for (int64_t k = 0; k < n; ++k) {
        Value a = el(in(op, 0), k), bb = el(in(op, 1), k), c = el(in(op, 2), k);
        if (contracted && (op.aux & kFmaNegProduct)) a = b().neg(a);
        if (contracted && (op.aux & kFmaNegAddend)) c = b().neg(c);
        const Value r = contracted   ? this->contracted(a, bb, c)
                        : use_hw_fma ? b().fma(a, bb, c)
                                     : call_nomem((const void*)&std_fma_pure,
                                                  kSigTernary, {a, bb, c});
        put(out(op), k, r);
      }
      return true;
    }
    case OpKind::Cmp: {
      const int64_t n = elementwise_len(op);
      static const Cond conds[] = {Cond::Lt, Cond::Le, Cond::Gt,
                                   Cond::Ge, Cond::Eq, Cond::Ne};
      if (n < 0 || op.sub >= 6) return false;
      for (int64_t k = 0; k < n; ++k) {
        const Value c =
            b().cmp(conds[op.sub], el(in(op, 0), k), el(in(op, 1), k));
        put(out(op), k, b().i32_to_f64(c), c, true);
      }
      return true;
    }
    case OpKind::Select: {
      const int64_t n = elementwise_len(op);
      if (n < 0) return false;
      for (int64_t k = 0; k < n; ++k) {
        const Value t = L(in(op, 0)) == 1
                            ? truth(in(op, 0))
                            : b().cmp(Cond::Ne, get(in(op, 0), k), cf(0.0));
        put(out(op), k, b().select(t, el(in(op, 1), k), el(in(op, 2), k)));
      }
      return true;
    }
    case OpKind::Cast: {
      if (!all_scalar(op)) return false;
      if ((CastOp)op.sub == CastOp::ToF64) {
        if (voff(out(op)) != voff(in(op, 0))) {
          const auto it = env_.find(voff(in(op, 0)));
          const Value iv = it != env_.end() ? it->second.i : Value{};
          const bool exact = it != env_.end() && it->second.iexact;
          put(out(op), 0, get(in(op, 0)), iv, exact);
        } else if (auto it = env_.find(voff(out(op))); it != env_.end()) {
          // Preserve the live output ValueId so flush() does not discard it
          // when remaining_[in(op, 0)] reaches 0 right after this op.
          it->second.val = kNone;
        }
        return true;
      }
      if ((CastOp)op.sub == CastOp::ToI1) {
        const Value c01 = b().select(truth(in(op, 0)), ci32(1), ci32(0));
        put(out(op), 0, b().i32_to_f64(c01), c01, true);
        return true;
      }
      return false;
    }
    case OpKind::Extract:
      return lower_extract(op);
    case OpKind::CheckIndex:
      return lower_check_index(op);
    case OpKind::TargetAdd:
      return lower_target_add(oi, op);
    case OpKind::TapePushF64:
      if (op_has_dyn(op)) return emit_dyn_helper(oi);
      return lower_push_f64(op);
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
      if (op_has_dyn(op)) return emit_dyn_helper(oi);
      return lower_pop_f64(op);
    case OpKind::TapePushBit:
      if (op.n_in < 1 || L(in(op, 0)) != 1) return false;
      push_tape_bit(in(op, 0));
      return true;
    case OpKind::TapePushTrip:
      if (op.n_in < 1 || L(in(op, 0)) != 1) return false;
      push_tape_trip(b().f64_to_i64(get(in(op, 0))));
      return true;
    case OpKind::Print:
    case OpKind::Reject:
    case OpKind::FatalError:
      return lower_message(op, op.kind == OpKind::Print    ? 0
                               : op.kind == OpKind::Reject ? 1
                                                           : 2);
    case OpKind::AdjRead: {
      if (op.n_in == 1 && op.n_out == 1 &&
          (is_dyn(in(op, 0)) || is_dyn(out(op, 0))))
        return emit_dyn_helper(oi);
      if (op.n_in != 1 || !has_cell(in(op, 0))) return false;
      const int64_t n = L(out(op));
      if (n == 0) return true;
      if (n < 1 || n > kMaxUnroll || L(in(op, 0)) < n) return false;
      for (int64_t k = 0; k < n; ++k)
        put(out(op), k, load_adj((coff(in(op, 0)) + k) * 8));
      return true;
    }
    case OpKind::AdjZero: {
      const auto emit_zero_adj = [&](int64_t base, int64_t n, int64_t lim) {
        if (n <= lim) {
          for (int64_t k = 0; k < n; ++k) store_adj((base + k) * 8, cf(0.0));
        } else {
          call_pure((const void*)&h_zero, mj::sig_of(&h_zero),
                    {base == 0 ? A_ : adj_addr(base * 8), ci(n)});
          last_adj_ = LastAdj{};
        }
      };
      if (op.law & kAdjZeroPrefix) {  // VmOp::AdjZeroPrefix: adj[0, aux)
        const int64_t n = (int64_t)op.aux;
        if (n > 0) {
          const Value skip =
              b().load(Type::I32, F_, fo::skip_adj_zero_prefix, kFrameTag);
          const mj::Block do_zero = block(), done = block();
          b().br_cond(b().cmp(mj::Cond::Eq, skip, b().ci32(0)), do_zero, {},
                      done, {});
          b().set_block(do_zero);
          emit_zero_adj(0, n, 64);
          b().br(done, {});
          b().set_block(done);
          last_adj_ = LastAdj{};
        }
        return true;
      }
      if (op.law & kAdjZeroRange) {
        if (op.n_in != 3 || !has_cell(in(op, 0)) || L(in(op, 1)) != 1 ||
            L(in(op, 2)) != 1)
          return false;
        const int64_t size = L(in(op, 0)), c = coff(in(op, 0));
        const Value lo = get(in(op, 1));
        const Value hi = get(in(op, 2));
        const mj::Block check_blk = block(), done = block();
        // Empty when !(hi >= lo) (NaN included), matching checked_range.
        b().br_cond(b().cmp(Cond::Ge, hi, lo), check_blk, {}, done, {});
        b().set_block(check_blk);
        const Value lo_i = b().f64_to_i64(lo);
        const Value hi_i = b().f64_to_i64(hi);
        const Value ok =
            b().band(b().band(b().cmp(Cond::Ge, lo, cf(1.0)),
                              b().cmp(Cond::Le, hi, cf((double)size))),
                     b().band(b().cmp(Cond::Eq, b().i64_to_f64(lo_i), lo),
                              b().cmp(Cond::Eq, b().i64_to_f64(hi_i), hi)));
        emit_in_cold(b(), branch_cold(b().cmp(Cond::Eq, ok, ci32(0))), true,
                     [&] {
                       store_cold_lp();
                       b().call((const void*)&h_throw_range,
                                mj::sig_of(&h_throw_range), {F_});
                     });
        const Value begin = b().sub(lo_i, ci(1));
        const Value len = b().sub(hi_i, begin);
        const Value dst = b().add(adj_addr(c * 8), b().shl(begin, ci(3)));
        call_pure((const void*)&h_zero, mj::sig_of(&h_zero), {dst, len});
        b().br(done, {});
        b().set_block(done);
        last_adj_ = LastAdj{};
        return true;
      }
      if (op.n_in != 1 || !has_cell(in(op, 0))) return false;
      if (is_dyn(in(op, 0))) return emit_dyn_helper(oi);
      const int64_t n = L(in(op, 0)), c = coff(in(op, 0));
      if (n > 0) emit_zero_adj(c, n, 16);
      return true;
    }
    case OpKind::AdjAccum: {
      const AdjMode dm = (AdjMode)op.sub;
      if (dm == AdjMode::DynLoadPull || dm == AdjMode::DynStorePull ||
          dm == AdjMode::DynZeroSlot)
        return lower_dyn_adj_elem(oi, op, dm);
      if ((dm >= AdjMode::DynFillPull && dm <= AdjMode::DynZeroSlot) ||
          op_has_dyn(op))
        return emit_dyn_helper(oi);
      if (dm == AdjMode::Index || dm == AdjMode::InsertPull)
        return lower_adj_indexed(op);
      return lower_adj_accum(op);
    }
    case OpKind::Copy:
      if (op.n_in == 1 && op.n_out == 1 &&
          (is_dyn(in(op, 0)) || is_dyn(out(op, 0))))
        return emit_dyn_helper(oi);
      return false;
    case OpKind::DynDim:
      return lower_dyn_dim(op);
    case OpKind::DynLoad:
      return lower_dyn_load(oi, op);
    case OpKind::DynStore:
      return lower_dyn_store(oi, op);
    case OpKind::DynAlloc:
    case OpKind::DynView:
    case OpKind::DynGather:
    case OpKind::DynScatterAdd:
    case OpKind::DynScatterAssign:
    case OpKind::DynMaterialize:
    case OpKind::DynNarrowToStatic:
      return emit_dyn_helper(oi);
    case OpKind::CallUdf: {
      if (op.sub == static_cast<uint16_t>(CallUdfMode::ReadTarget)) {
        if (op.n_out != 1) return false;
        const Value prefix = b().load(Type::F64, F_, fo::lp_prefix, kFrameTag);
        const Value eff =
            b().add(b().add(prefix, getk(kKeyLp)), getk(kKeyLpComp));
        put(out(op, 0), 0, eff);
        return true;
      }
      if (op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)) {
        if (op.n_in != 1) return false;
        if (has_cell(in(op, 0))) {
          const mj::Block has_adj = block(), done = block();
          b().br_cond(b().cmp(Cond::Ne, A_, ci(0)), has_adj, {}, done, {});
          b().set_block(has_adj);
          const Value adj_v = load_adj(coff(in(op, 0)) * 8);
          const Value cur = b().load(Type::F64, F_, fo::lp_adj, kFrameTag);
          b().store(b().add(cur, adj_v), F_, fo::lp_adj, kFrameTag);
          b().br(done, {});
          b().set_block(done);
        }
        return true;
      }
      if (target_.isa == mj::Isa::Wasm) return emit_dyn_helper(oi);
      flush();
      forget_frame();
      tape_credit_ = {};
      last_adj_ = LastAdj{};
      const Value rc =
          b().call((const void*)&h_call_udf_jit, mj::sig_of(&h_call_udf_jit),
                   {F_, ci32((int32_t)fn_idx_), ci32((int32_t)oi.v),
                    ptr(static_cast<const void*>(&code_))});
      check_rc(rc);
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId ov = out(op, k);
        forget_range(voff(ov), voff(ov) + slot_len(ov));
      }
      return true;
    }
    case OpKind::Insert:
      return lower_insert(op);
    case OpKind::CallKernel:
    case OpKind::Rng:
      return lower_kernel(oi, op);
    case OpKind::For:
      return lower_for(oi, op, depth);
    case OpKind::While:
      return lower_while(op, depth);
    case OpKind::If:
      return lower_if(op, depth);
    default:
      return false;
  }
}

bool Emitter::lower_arg(const Op& op) {
  if (op.n_out != 1) return false;
  const ValueId y = out(op);
  const int64_t len = L(y);
  if (len <= 0) return true;
  const Value data = load_ptr(F_, fo::data, kFramePtrTag);
  emit_in_cold(b(), branch_cold(b().cmp(Cond::Eq, data, ci(0))), true, [&] {
    store_cold_lp();
    b().call((const void*)&h_throw_logic, mj::sig_of(&h_throw_logic),
             {F_, ptr("StanLIR: no data bound")});
  });
  const Value src = b().add(data, ci((int64_t)op.aux * 8));
  if (len <= 4) {
    for (int64_t k = 0; k < len; ++k)
      put(y, k, b().load(Type::F64, src, (int32_t)(k * 8)));
    return true;
  }
  forget_value(y);
  call_pure((const void*)&h_copy, mj::sig_of(&h_copy),
            {b().add(V_, ci(voff(y) * 8)), src, ci(len)});
  return true;
}

bool Emitter::lower_message(const Op& op, int32_t kind) {
  auto slot = std::make_unique<MessageSlot>();
  slot->kind = kind;
  slot->aux = op.aux;
  slot->offs.reserve((size_t)op.n_in);
  slot->lens.reserve((size_t)op.n_in);
  for (int k = 0; k < op.n_in; ++k) {
    const ValueId v = in(op, k);
    const auto& vt = m_.type(v);
    const int64_t slen = vt.storage_doubles();
    flush_range(voff(v), voff(v) + slen);
    slot->offs.push_back(voff(v));
    slot->lens.push_back(vt.is_dyn() ? -1 : slen);
  }
  Value rc;
  if (kind == 0) {
    rc = call_helper((const void*)&h_message, mj::sig_of(&h_message),
                     {F_, ptr(slot.get())});
  } else {
    store_cold_lp();
    rc = b().call((const void*)&h_message, mj::sig_of(&h_message),
                  {F_, ptr(slot.get())});
  }
  code_.messages.push_back(std::move(slot));
  check_rc(rc);
  return true;
}

bool Emitter::lower_target_add(OpId oi, const Op& op) {
  const ValueId x = in(op, 0);
  const int64_t len = L(x);
  if (len == 0) return true;
  if (len != 1) return false;  // vector TargetAdd handled in lower_vec
  const Value v = get(x);
  const bool comp = (op.flags & kCompensated) != 0;
  if (comp) {
    Value c = getk(kKeyLp), e = getk(kKeyLpComp);
    fold_add(c, e, v);
    putk(kKeyLp, c);
    putk(kKeyLpComp, e);
  } else {
    putk(kKeyLp, b().add(getk(kKeyLp), v));
  }
  return true;
}

// ---------------------------------------------------------------------------
// Unary and binary
// ---------------------------------------------------------------------------

namespace {
mj::math::MathEmitter scalar_math(mj::Builder& b) {
  return mj::math::MathEmitter::scalar(b,
                                       block_math::BlockMathPolicy::use_fma());
}

const void* vtable_fn(uint32_t aux, bool adj) noexcept {
  if (aux == OP_LOG_INV_LOGIT)
    return adj ? (const void*)&vtable_log_inv_logit_adj<false>
               : (const void*)&vtable_log_inv_logit<false>;
  if (aux == OP_LOG1M_INV_LOGIT)
    return adj ? (const void*)&vtable_log_inv_logit_adj<true>
               : (const void*)&vtable_log_inv_logit<true>;
  return adj ? (const void*)&vtable_log1m_exp_adj
             : (const void*)&vtable_log1m_exp;
}

const void* inline_table_fn(uint32_t aux) {
  if (aux == OP_LOG_INV_LOGIT) return (const void*)&ordinal_log_inv_logit;
  if (aux == OP_LOG1M_INV_LOGIT) return (const void*)&ordinal_log1m_inv_logit;
  if (aux == OP_LOG1M_EXP) return (const void*)&ordinal_log1m_exp;
  if (aux == OP_INV_CLOGLOG) return (const void*)&inv_cloglog_value_pure;
  return nullptr;
}
}  // namespace

Value Emitter::emit_elem_math(UnaryOp u, Value x) {
  return u == UnaryOp::Exp     ? emit_exp_scalar(x)
         : u == UnaryOp::Log1p ? emit_log1p_scalar(x)
         : u == UnaryOp::Log   ? emit_log_scalar(x)
                               : emit_expm1_scalar(x);
}

Value Emitter::emit_exp_scalar(Value x) {
  return scalar_math(b()).exp_scalar(x, (const void*)&cold_std_exp, kConstTag);
}

Value Emitter::emit_log1p_tiny(Value x) {
  return scalar_math(b()).log1p_tiny(x);
}

Value Emitter::emit_log1p_scalar(Value x) {
  return scalar_math(b()).log1p_scalar(x, (const void*)&cold_std_log1p,
                                       kConstTag);
}

Value Emitter::emit_log_scalar(Value x) {
  return scalar_math(b()).log_scalar(x, (const void*)&cold_std_log, kConstTag);
}

Value Emitter::emit_expm1_scalar(Value x) {
  return scalar_math(b()).expm1_scalar(x, (const void*)&cold_std_expm1,
                                       kConstTag);
}

Value Emitter::emit_pow_const(Value x, double y) {
  // Mirror block_math::pow_scalar op-for-op for constant y.
  if (y == 0.0) return cf(1.0);
  if (y == 1.0) return x;
  if (y == 2.0) return b().mul(x, x);
  if (y == -1.0) return b().div(cf(1.0), x);
  if (y == 3.0) return b().mul(b().mul(x, x), x);
  if (y == 4.0) {
    const Value x2 = b().mul(x, x);
    return b().mul(x2, x2);
  }
  const bool half = y == 0.5 || y == -0.5;
  Value ok, t;
  if (half) {
    ok = b().cmp(Cond::Ge, x, cf(0.0));
  } else {
    t = y == -2.0 ? b().mul(x, x) : b().mul(b().mul(x, x), x);
    const Value at = y == -2.0 ? t : b().abs(t);
    ok = b().band(b().cmp(Cond::Ge, at, cf(std::numeric_limits<double>::min())),
                  b().cmp(Cond::Lt, at, cf(kInf)));
  }
  const mj::Block cold = block({}, true), hot = block(),
                  done = block({Type::F64});
  b().br_cond(ok, hot, {}, cold, {});
  b().set_block(cold);
  b().br(done, {b().call((const void*)&cold_std_pow, kSigBinary, {x, cf(y)},
                         /*nomem=*/true)});
  b().set_block(hot);
  if (half) {
    const Value s = b().sqrt(b().add(x, cf(0.0)));
    b().br(done, {y == 0.5 ? s : b().div(cf(1.0), s)});
  } else {
    b().br(done, {b().div(cf(1.0), t)});
  }
  b().set_block(done);
  return b().param(done, 0);
}

bool Emitter::lower_unary(const Op& op) {
  const UnaryOp u = (UnaryOp)op.sub;
  if (u == UnaryOp::Table && op.n_in == 1 && op.n_out == 1 &&
      is_fast_table_op(op.aux)) {
    const int64_t vn = L(out(op));
    if (vn > 1 && L(in(op, 0)) == vn) {
      const int64_t xi = (int64_t)voff(in(op, 0)), yi = (int64_t)voff(out(op));
      if (xi + vn <= yi || yi + vn <= xi || xi == yi) {
        flush_range(xi, xi + vn);
        forget_value(out(op));
        b().call(vtable_fn(op.aux, false),
                 mj::sig_of(&vtable_log_inv_logit<false>),
                 {b().add(V_, ci(xi * 8)), b().add(V_, ci(yi * 8)), ci(vn)},
                 /*nomem=*/false);
        return true;
      }
    }
  }
  const int64_t n = elementwise_len(op);
  if (n < 0) return false;
  switch (u) {
    case UnaryOp::Neg:
    case UnaryOp::Sqrt:
    case UnaryOp::Square:
    case UnaryOp::Fabs:
    case UnaryOp::Inv:
    case UnaryOp::Not:
    case UnaryOp::Floor:
    case UnaryOp::Ceil:
    case UnaryOp::Trunc:
    case UnaryOp::Round: {
      for (int64_t k = 0; k < n; ++k) {
        const Value x = el(in(op, 0), k);
        if (u == UnaryOp::Not) {
          const Value c = b().cmp(Cond::Eq, x, cf(0.0));
          put(out(op), k, b().i32_to_f64(c), c, true);
          continue;
        }
        const Value y = u == UnaryOp::Neg      ? b().neg(x)
                        : u == UnaryOp::Sqrt   ? b().sqrt(x)
                        : u == UnaryOp::Square ? b().mul(x, x)
                        : u == UnaryOp::Fabs   ? b().abs(x)
                        : u == UnaryOp::Inv    ? b().div(cf(1.0), x)
                        : u == UnaryOp::Floor  ? b().floor(x)
                        : u == UnaryOp::Ceil   ? b().ceil(x)
                        : u == UnaryOp::Trunc  ? b().trunc(x)
                                               : b().round(x);
        put(out(op), k, y);
      }
      return true;
    }
    default: {
      // Stan Math's log1p (aux kLog1pChecked) and log1m: NaN comes back as
      // x (log1m: -x), x < -1 (log1m: x > 1) throws, and any other x is
      // std::log1p(x) (log1m: of -x). Only the throwing case calls the
      // interpreter's unary_value, for its message.
      // A plain call: unary_value reads only x, and the fast path's env
      // must not see the stores that call_helper's flush would make on the
      // cold path alone.
      const auto cold_throw_unary = [&](Value bad, Value x, int64_t k) {
        emit_in_cold(b(), branch_cold(bad), true, [&] {
          store_cold_lp();
          b().call((const void*)&h_unary, mj::sig_of(&h_unary),
                   {F_, ci32((int32_t)op.sub), ci32((int32_t)op.aux), x,
                    b().add(V_, ci((voff(out(op)) + k) * 8))});
        });
      };
      const bool checked_log1p = u == UnaryOp::Log1p && op.aux == kLog1pChecked;
      if (checked_log1p || u == UnaryOp::Log1m) {
        for (int64_t k = 0; k < n; ++k) {
          const Value x = el(in(op, 0), k);
          const Value bad = checked_log1p ? b().cmp(Cond::Lt, x, cf(-1.0))
                                          : b().cmp(Cond::Gt, x, cf(1.0));
          cold_throw_unary(bad, x, k);
          const Value arg = checked_log1p ? x : b().neg(x);
          const Value r = emit_log1p_scalar(arg);
          put(out(op), k, b().select(b().cmp(Cond::Ne, x, x), arg, r));
        }
        return true;
      }
      const int64_t xi = (int64_t)voff(in(op, 0));
      const int64_t yi = (int64_t)voff(out(op));
      const bool disjoint = xi + L(in(op, 0)) <= yi || yi + n <= xi;
      const bool sorted_rec = u == UnaryOp::Lgamma &&
                              op.aux == kLgammaSortedRec && disjoint && n >= 4;
      const bool block_math =
          sorted_rec || vmvec::unary_uses_block_math(u, n, disjoint);
      if (can_inline_elem_math(u, op.aux) && !block_math && n <= 4 &&
          (n == 1 || disjoint || xi >= yi)) {
        for (int64_t k = 0; k < n; ++k)
          put(out(op), k, emit_elem_math(u, el(in(op, 0), k)));
        return true;
      }
      if (n == 1 && (u == UnaryOp::Phi || u == UnaryOp::InvPhi)) {
        const Value x = el(in(op, 0), 0);
        const bool is_phi = u == UnaryOp::Phi;
        const Value bad = is_phi
                              ? b().cmp(Cond::Ne, x, x)
                              : b().cmp(Cond::Ne,
                                        b().band(b().cmp(Cond::Ge, x, cf(0.0)),
                                                 b().cmp(Cond::Le, x, cf(1.0))),
                                        ci32(1));
        cold_throw_unary(bad, x, 0);
        const void* fn = is_phi ? (const void*)&phi_unchecked_pure
                                : (const void*)&inv_phi_unchecked_pure;
        put(out(op), 0, call_nomem(fn, kSigUnary, {x}));
        return true;
      }
      if (n == 1 && u == UnaryOp::Table) {
        if (op.aux == OP_LOG_INV_LOGIT || op.aux == OP_LOG1M_INV_LOGIT) {
          const Value raw = el(in(op, 0), 0);
          const Value x = op.aux == OP_LOG1M_INV_LOGIT ? b().neg(raw) : raw;
          const auto ops = make_mj_ordinal_ops(
              b(), [this](std::initializer_list<Type> ts) { return block(ts); },
              [this] { return block({}, true); },
              [this](double c) { return cf(c); },
              [this](Value v) { return emit_exp_scalar(v); },
              [this](Value v) { return emit_log1p_scalar(v); },
              [this](Value v) { return emit_expm1_scalar(v); });
          put(out(op), 0,
              log_inv_logit_value_ops(
                  ops, x, block_math::kExpTabMaxAbs, [&](Value v) {
                    return call_nomem((const void*)&ordinal_log_inv_logit,
                                      kSigUnary, {v});
                  }));
          return true;
        }
        if (const void* fn = inline_table_fn(op.aux)) {
          put(out(op), 0, call_nomem(fn, kSigUnary, {el(in(op, 0), 0)}));
          return true;
        }
      }
      // A libm function that cannot throw: call it directly, as the
      // interpreter's unary_value does, unless vmvec::unary_uses_block_math
      // routes this op and shape through block_math.
      const PureUnary f = block_math ? nullptr : pure_unary(op.sub, op.aux);
      if (f) {
        for (int64_t k = 0; k < n; ++k)
          put(out(op), k,
              call_nomem((const void*)f, kSigUnary, {el(in(op, 0), k)}));
        return true;
      }
      if (n != 1) return false;
      // The interpreter's own unary_value: same libm, same bits.
      const Value x = get(in(op, 0));
      forget_value(out(op));
      const Value dst = b().add(V_, ci(voff(out(op)) * 8));
      const Value rc = call_helper(
          (const void*)&h_unary, mj::sig_of(&h_unary),
          {F_, ci32((int32_t)op.sub), ci32((int32_t)op.aux), x, dst});
      check_rc(rc);
      return true;
    }
  }
}

bool Emitter::lower_binary(const Op& op) {
  const BinaryOp bop = (BinaryOp)op.sub;
  const int64_t n = elementwise_len(op);
  if (n < 0) return false;
  switch (bop) {
    case BinaryOp::Add:
    case BinaryOp::Sub:
    case BinaryOp::Mul:
    case BinaryOp::Div:
      for (int64_t k = 0; k < n; ++k) {
        const Value x = el(in(op, 0), k), z = el(in(op, 1), k);
        put(out(op), k,
            bop == BinaryOp::Add   ? b().add(x, z)
            : bop == BinaryOp::Sub ? b().sub(x, z)
            : bop == BinaryOp::Mul ? b().mul(x, z)
                                   : b().div(x, z));
      }
      return true;
    case BinaryOp::Fmax:
    case BinaryOp::Fmin:
      for (int64_t k = 0; k < n; ++k) {
        const Value x = el(in(op, 0), k), z = el(in(op, 1), k);
        put(out(op), k,
            emit_extremum_value(
                b(), Type::F64, [this](double c) { return cf(c); },
                bop == BinaryOp::Fmax, x, z));
      }
      return true;
    case BinaryOp::IAdd:
    case BinaryOp::ISub:
    case BinaryOp::IMul:
      // int_arith: to_int (truncating), then 32-bit wrapping arithmetic.
      for (int64_t k = 0; k < n; ++k) {
        const Value x = geti(in(op, 0), L(in(op, 0)) == 1 ? 0 : k);
        const Value z = geti(in(op, 1), L(in(op, 1)) == 1 ? 0 : k);
        const Value w = bop == BinaryOp::IAdd   ? b().add(x, z)
                        : bop == BinaryOp::ISub ? b().sub(x, z)
                                                : b().mul(x, z);
        put(out(op), k, b().i32_to_f64(w), w, true);
      }
      return true;
    case BinaryOp::And:
    case BinaryOp::Or: {
      if (n != 1) return false;
      // truth() reuses the i32 of an operand that is an exact 0 or 1 int.
      const Value x = truth01(in(op, 0)), z = truth01(in(op, 1));
      const Value w = bop == BinaryOp::And ? b().band(x, z) : b().bor(x, z);
      put(out(op), 0, b().i32_to_f64(w), w, true);
      return true;
    }
    case BinaryOp::LogDiffExp: {
      if (n != 1) return false;
      const Value x = el(in(op, 0), 0), y = el(in(op, 1), 0);
      const auto ops = make_mj_lde_ops(
          b(), [this](std::initializer_list<Type> ts) { return block(ts); },
          [this] { return block({}, true); },
          [this](double c) { return cf(c); });
      put(out(op), 0, log_diff_exp_value_ops(ops, x, y, [&] {
            return call_nomem((const void*)&cold_log_diff_exp, kSigBinary,
                              {x, y});
          }));
      return true;
    }
    case BinaryOp::Lbeta: {
      if (n != 1) return false;
      const Value a = el(in(op, 0), 0), z = el(in(op, 1), 0);
      const Value neg =
          b().bor(b().cmp(Cond::Lt, a, cf(0.0)), b().cmp(Cond::Lt, z, cf(0.0)));
      const Value no_nan =
          b().band(b().cmp(Cond::Eq, a, a), b().cmp(Cond::Eq, z, z));
      emit_in_cold(b(), branch_cold(b().band(neg, no_nan)), true, [&] {
        store_cold_lp();
        b().call((const void*)&h_binary, mj::sig_of(&h_binary),
                 {F_, ci32((int32_t)op.sub), a, z,
                  b().add(V_, ci(voff(out(op)) * 8))});
      });
      put(out(op), 0,
          call_nomem((const void*)&block_math::lbeta_unchecked_scalar_fn,
                     kSigBinary, {a, z}));
      return true;
    }
    case BinaryOp::Pow: {
      const auto it = L(in(op, 1)) == 1 ? fn_consts_.vals.find(in(op, 1).v)
                                        : fn_consts_.vals.end();
      if (it != fn_consts_.vals.end()) {
        const double cv = it->second;
        const bool fast = block_math::is_fast_pow_exp(cv);
        for (int64_t k = 0; k < n; ++k) {
          const Value x = el(in(op, 0), k);
          put(out(op), k,
              fast ? emit_pow_const(x, cv)
                   : b().call((const void*)&cold_std_pow, kSigBinary,
                              {x, cf(cv)}, /*nomem=*/true));
        }
        return true;
      }
      [[fallthrough]];
    }
    default: {
      const uint8_t strides = static_cast<uint8_t>(
          ((L(in(op, 0)) == n) ? 2u : 0u) | ((L(in(op, 1)) == n) ? 1u : 0u));
      if (bop == BinaryOp::Pow ||
          !vmvec::binary_uses_block_math(bop, n, strides)) {
        if (const PureBinary f = pure_binary(op.sub)) {
          for (int64_t k = 0; k < n; ++k)
            put(out(op), k,
                call_nomem((const void*)f, kSigBinary,
                           {el(in(op, 0), k), el(in(op, 1), k)}));
          return true;
        }
      }
      if (n != 1) return false;
      const Value x = get(in(op, 0)), z = get(in(op, 1));
      forget_value(out(op));
      const Value dst = b().add(V_, ci(voff(out(op)) * 8));
      const Value rc =
          call_helper((const void*)&h_binary, mj::sig_of(&h_binary),
                      {F_, ci32((int32_t)op.sub), x, z, dst});
      check_rc(rc);
      return true;
    }
  }
}

// ---------------------------------------------------------------------------
// Index checks and slow paths
// ---------------------------------------------------------------------------

Value Emitter::iv_in_range(ValueId v, int64_t size) const {
  for (const LoopIv& iv : loop_ivs_)
    if (iv.v == v.v)
      return iv.known && iv.lo >= 0 && iv.hi < size ? iv.ctr : Value{};
  return Value{};
}

int64_t Emitter::const_index(ValueId v, int64_t size) const {
  const auto it = fn_consts_.vals.find(v.v);
  if (it == fn_consts_.vals.end()) return -1;
  const double raw = it->second;
  if (!(raw >= 0.0 && raw < (double)size) || raw != std::trunc(raw)) return -1;
  return (int64_t)raw;
}

bool Emitter::small_iconst(ValueId v, int64_t* c) const {
  if (L(v) != 1) return false;
  const auto it = fn_consts_.vals.find(v.v);
  if (it == fn_consts_.vals.end()) return false;
  const double x = it->second;
  if (!(x >= -4095.0 && x <= 4095.0) || x != std::trunc(x)) return false;
  *c = (int64_t)x;
  return true;
}

mj::Block Emitter::branch_cold(Value bad) {
  const mj::Block cold = block({}, true), cont = block();
  b().br_cond(bad, cold, {}, cont, {});
  b().set_block(cont);
  return cold;
}

// The checked index of raw (f64) into `size` elements, as the interpreter's
// checked_index takes it: an exact int in [0, size). Out of range or
// non-integer branches to a cold h_throw_index + fail_now block.
Value Emitter::checked_index_val(Value raw, int64_t size) {
  const Value x = b().f64_to_i64(raw);
  const Value back = b().i64_to_f64(x);
  const Value bad =
      b().bor(b().cmp(Cond::Ne, back, raw), b().cmp(Cond::Uge, x, ci(size)));
  emit_in_cold(b(), branch_cold(bad), true, [&] {
    store_cold_lp();
    b().call((const void*)&h_throw_index, mj::sig_of(&h_throw_index),
             {F_, raw, ci(size)});
  });
  return x;
}

Value Emitter::checked_index_of(ValueId v, int64_t size) {
  if (const int64_t k = const_index(v, size); k >= 0) return ci(k);
  if (const Value ctr = iv_in_range(v, size); ctr.valid()) return ctr;
  auto check_u64 = [&](Value x) {
    emit_in_cold(b(), branch_cold(b().cmp(Cond::Uge, x, ci(size))), true, [&] {
      store_cold_lp();
      b().call((const void*)&h_throw_index, mj::sig_of(&h_throw_index),
               {F_, b().i64_to_f64(x), ci(size)});
    });
    return x;
  };
  for (const LoopIv& iv : loop_ivs_)
    if (iv.v == v.v) return check_u64(iv.ctr);
  Value i;
  const bool exact = get_exact_int(v, 0, &i);
  if (const auto* r = table_range(v); r && r->first >= 0 && r->second < size)
    return exact ? b().sext(i) : b().f64_to_i64(get(v));
  if (exact) return check_u64(b().sext(i));
  return checked_index_val(get(v), size);
}

Value Emitter::checked_run_start(ValueId idx, int64_t size, int64_t n) {
  const Value s = checked_index_of(idx, size);
  const Value bad = b().cmp(Cond::Gt, ci(n), b().sub(ci(size), s));
  emit_in_cold(b(), branch_cold(bad), true, [&] {
    store_cold_lp();
    b().call((const void*)&h_throw_index, mj::sig_of(&h_throw_index),
             {F_, cf((double)size), ci(size)});
  });
  return s;
}

// Column-major flat index matching ColdCtx::flat_index.
Value Emitter::emit_flat_index(const Op& op, int first, int count,
                               const ir::Type& t) {
  const int64_t size = t.size();
  if (count == 1 && (t.rank == 1 || L(in(op, first)) == 1))
    return checked_index_of(in(op, first), size);
  if (count != t.rank) {
    emit_throw_logic("StanLIR: index count does not match rank");
    return ci(0);
  }
  bool all_const = true;
  int64_t cflat = 0, cstride = 1;
  for (int d = 0; d < count; ++d) {
    const int64_t k = const_index(in(op, first + d), t.dims[(size_t)d]);
    if (k < 0) {
      all_const = false;
      break;
    }
    cflat += k * cstride;
    cstride *= t.dims[(size_t)d];
  }
  if (all_const) return ci(cflat);
  Value flat;
  int64_t stride = 1;
  for (int d = 0; d < count; ++d) {
    const Value i = checked_index_of(in(op, first + d), t.dims[(size_t)d]);
    const Value term = stride == 1 ? i : b().mul(i, ci(stride));
    flat = d == 0 ? term : b().add(flat, term);
    stride *= t.dims[(size_t)d];
  }
  return flat;
}

bool Emitter::lower_extract(const Op& op) {
  if (op.n_in < 2 || op.n_out != 1 || L(out(op)) != 1) return false;
  const ValueId x = in(op, 0);
  const auto& t = m_.type(x);
  const int64_t size = t.size();
  if (size >= (1ll << 31)) return false;
  Value idx;
  if (op.n_in == 2 && (t.rank == 1 || L(in(op, 1)) == 1)) {
    if (const int64_t k = const_index(in(op, 1), size); k >= 0) {
      put(out(op), 0, get(x, k));
      return true;
    }
    idx = iv_in_range(in(op, 1), size);
  }
  if (!idx.valid()) idx = emit_flat_index(op, 1, op.n_in - 1, t);
  flush_range(voff(x), voff(x) + size);
  const ElemAddr a = elem_addr(V_, voff(x), idx);
  put(out(op), 0, b().load_idx(Type::F64, a.base, a.idx, 3, vtag_idx(x)));
  return true;
}

bool Emitter::lower_check_index(const Op& op) {
  if (op.n_in < 1 || L(in(op, 0)) != 1) return false;
  const Value r = get(in(op, 0));
  // r < 1 (or NaN) or r > aux fails.
  const Value bad =
      b().bor(b().cmp(Cond::Ne, b().cmp(Cond::Ge, r, cf(1.0)), ci32(1)),
              b().cmp(Cond::Gt, r, cf((double)op.aux)));
  emit_in_cold(b(), branch_cold(bad), true, [&] {
    store_cold_lp();
    b().call((const void*)&h_throw_check_index,
             mj::sig_of(&h_throw_check_index),
             {F_, r, ci((int64_t)op.aux), ci32((int32_t)op.sub)});
  });
  if (op.n_out > 0) {
    if (voff(out(op)) != voff(in(op, 0))) {
      Value iv;
      const bool exact = get_exact_int(in(op, 0), 0, &iv);
      put(out(op), 0, r, iv, exact);
    } else if (auto it = env_.find(voff(out(op))); it != env_.end()) {
      // Preserve the live output ValueId so flush() does not discard it when
      // remaining_[in(op, 0)] reaches 0 right after this op.
      it->second.val = kNone;
    }
  }
  return true;
}

// kInsertSaveOld: the old element goes onto the f64 tape after the index
// check and before the write, as in exec_insert.
bool Emitter::lower_insert(const Op& op) {
  if (op.n_in < 3 || (op.law & kInsertRun)) return false;
  const int n_idx = op.n_in - 2;
  if (n_idx == 1 && m_.type(in(op, 1)).rank >= 1) return false;  // lower_vec
  const bool save_old = (op.law & kInsertSaveOld) != 0;
  const ValueId x = in(op, 0), v = in(op, op.n_in - 1), y = out(op);
  if (L(v) != 1) return false;
  const auto& t = m_.type(x);
  const int64_t size = L(x);
  if (L(y) != size) return false;
  if (n_idx == 1 && (t.rank == 1 || L(in(op, 1)) == 1)) {
    const ValueId idx = in(op, 1);
    const bool ov = voff(y) != voff(x) && voff(y) < voff(x) + size &&
                    voff(x) < voff(y) + size;
    if (!ov) {
      if (const int64_t k = const_index(idx, size);
          k >= 0 && (voff(y) == voff(x) || size <= kMaxUnroll)) {
        if (save_old) push_tape_f64(get(x, k));
        if (voff(y) != voff(x))
          for (int64_t j = 0; j < size; ++j)
            if (j != k) put(y, j, get(x, j));
        put(y, k, get(v));
        return true;
      }
      if (const Value ctr = iv_in_range(idx, size);
          ctr.valid() && voff(y) == voff(x)) {
        const Value rv = get(v);
        flush_range(voff(y), voff(y) + size);
        forget_range(voff(y), voff(y) + size);
        const ElemAddr a = elem_addr(V_, voff(y), ctr);
        if (save_old)
          push_tape_f64(b().load_idx(Type::F64, a.base, a.idx, 3, vtag_idx(y)));
        b().store_idx(rv, a.base, a.idx, 3, vtag_idx(y));
        return true;
      }
    }
  }
  const Value at = emit_flat_index(op, 1, n_idx, t);
  const Value rv = get(v);
  flush_range(voff(x), voff(x) + size);
  flush_range(voff(y), voff(y) + size);
  if (save_old) {
    const ElemAddr o = elem_addr(V_, voff(x), at);
    push_tape_f64(b().load_idx(Type::F64, o.base, o.idx, 3, vtag_idx(x)));
  }
  if (!(op.law & kInsertSkipBase) && voff(y) != voff(x)) {
    const bool ov = voff(y) < voff(x) + size && voff(x) < voff(y) + size;
    if (!ov && size <= kMaxUnroll) {
      for (int64_t k = 0; k < size; ++k) {
        const Value e = b().load(Type::F64, V_, (int32_t)((voff(x) + k) * 8),
                                 vtag(voff(x) + k, voff(x) + k + 1));
        b().store(e, V_, (int32_t)((voff(y) + k) * 8),
                  vtag(voff(y) + k, voff(y) + k + 1));
      }
    } else {
      const Value d = b().add(V_, ci(voff(y) * 8));
      const Value s = b().add(V_, ci(voff(x) * 8));
      call_pure((const void*)&h_copy, mj::sig_of(&h_copy), {d, s, ci(size)});
    }
  }
  forget_range(voff(y), voff(y) + size);
  const ElemAddr a = elem_addr(V_, voff(y), at);
  b().store_idx(rv, a.base, a.idx, 3, vtag_idx(y));
  return true;
}

// ---------------------------------------------------------------------------
// Compensated sums and adjoint cells
// ---------------------------------------------------------------------------

Emitter::TwoSumStep Emitter::two_sum_step(Value c, Value x, bool vector) {
  const Value s = b().add(c, x);
  // err = two_sum_error(c, x, s)
  const Value bp = b().sub(s, c);
  const Value err = b().add(b().sub(c, b().sub(s, bp)), b().sub(x, bp));
  // z is 0 when s and err are finite and NaN otherwise.
  const Value z = b().add(b().sub(s, s), b().sub(err, err));
  const Value ok =
      vector ? b().all(b().cmp(Cond::Eq, z, z)) : b().cmp(Cond::Ord, z, z);
  return {s, err, ok};
}

// fold_add(c, x, e) (stanlir_block_prog.hpp) with the same operations in
// the same order. When s and two_sum_error are both finite, e += err;
// anything else goes to a cold block that follows every branch of fold_add.
void Emitter::fold_add(Value& c, Value& e, Value x) {
  const TwoSumStep ts = two_sum_step(c, x, /*vector=*/false);
  const Value s = ts.s, err1 = ts.err;
  const mj::Block slow = block({}, true), join = block({Type::F64});
  b().br_cond(ts.finite_ok, join, {b().add(e, err1)}, slow, {});
  b().set_block(slow);
  {
    const Value fin = b().cmp(Cond::Lt, b().abs(s), cf(kInf));
    const Value fin1 = b().cmp(Cond::Lt, b().abs(err1), cf(kInf));
    // err = 2 * two_sum_error(0.5 c, 0.5 x, 0.5 s)
    const Value h = cf(0.5);
    const Value a5 = b().mul(c, h), b6 = b().mul(x, h), s7 = b().mul(s, h);
    const Value bp2 = b().sub(s7, a5);
    const Value err2 = b().mul(
        cf(2.0), b().add(b().sub(a5, b().sub(s7, bp2)), b().sub(b6, bp2)));
    const Value err = b().select(fin1, err1, err2);
    b().br(join, {b().select(fin, b().add(e, err), e)});
  }
  b().set_block(join);
  e = b().param(join, 0);
  c = s;
}

bool Emitter::has_unary_pullback_into(UnaryOp u) {
  return u == UnaryOp::Lgamma || u == UnaryOp::InvLogit ||
         u == UnaryOp::Expm1 || u == UnaryOp::Phi || u == UnaryOp::InvPhi ||
         u == UnaryOp::Log1pExp || has_inline_unary_pullback(u);
}

Value Emitter::unary_pullback_into(UnaryOp u, Value s, const ValueFn& acc,
                                   const ValueFn& x, const ValueFn& y) {
  if (u == UnaryOp::Erfc || u == UnaryOp::Lgamma || u == UnaryOp::Log1pExp) {
    const void* fn = u == UnaryOp::Erfc     ? (const void*)&erfc_slope_pure
                     : u == UnaryOp::Lgamma ? (const void*)&digamma_pure
                                            : (const void*)&log1p_exp_slope;
    const Value a = u == UnaryOp::Log1pExp ? Value{} : acc();
    const Value sl = call_nomem(fn, kSigUnary, {x()});
    return b().add(u == UnaryOp::Log1pExp ? acc() : a, b().mul(s, sl));
  }
  const auto log_ops = [&] {
    return make_mj_logistic_ops(
        b(), [this](std::initializer_list<Type> ts) { return block(ts); },
        [this] { return block({}, true); }, [this](double c) { return cf(c); },
        [this](Value v) {
          return call_nomem((const void*)&cold_std_exp, kSigUnary, {v});
        });
  };
  if (u == UnaryOp::Expm1) {
    const Value rx = x(), ry = y();
    auto o = log_ops();
    return b().add(acc(), expm1_pullback_ops(o, rx, ry, s));
  }
  if (u == UnaryOp::Phi) {
    const Value rx = x();
    const Value ex = emit_exp_scalar(b().mul(b().mul(cf(-0.5), rx), rx));
    return b().add(acc(),
                   b().mul(b().mul(s, cf(block_math::kPhiInvSqrtTwoPi)), ex));
  }
  if (u == UnaryOp::InvPhi) {
    const Value ry = y();
    const Value e_half = emit_exp_scalar(b().mul(cf(0.25), b().mul(ry, ry)));
    const Value scale = b().mul(cf(block_math::kSqrtTwoPi), e_half);
    return b().add(acc(), b().mul(b().mul(s, scale), e_half));
  }
  if (u == UnaryOp::InvLogit) {
    const Value a = acc(), rx = x(), ry = y();
    auto o = log_ops();
    return b().add(a, b().mul(s, logistic_slope_ops(o, rx, ry)));
  }
  if (!has_unary_pullback_into(u)) return Value{};
  return emit_unary_pullback_into(
      b(), Type::F64, [this](double c) { return cf(c); }, u, s, acc, x, y,
      [this](Value arg) { return emit_exp_scalar(arg); });
}

Value Emitter::adj_addr(int64_t byte_off) { return b().add(A_, ci(byte_off)); }

Emitter::ElemAddr Emitter::elem_addr(Value root, int64_t elem, Value idx) {
  if (elem == 0) return {root, idx};
  return {b().add(root, ci(elem * 8)), idx};
}

Value Emitter::load_adj(int64_t byte_off) {
  if (last_adj_.off == byte_off && last_adj_.seq + 1 >= op_seq_ &&
      last_adj_.blk == b().current().id)
    return last_adj_.v;
  return b().load(Type::F64, A_, (int32_t)byte_off,
                  atag(byte_off / 8, byte_off / 8 + 1));
}

void Emitter::store_adj(int64_t byte_off, Value x) {
  b().store(x, A_, (int32_t)byte_off, atag(byte_off / 8, byte_off / 8 + 1));
  last_adj_ = LastAdj{byte_off, x, op_seq_, b().current().id};
}

// cell (+)= x, or -= x when neg; overwrite: cell = x (or -x).
void Emitter::acc_adj(int64_t byte_off, Value x, bool overwrite, bool neg) {
  Value r;
  if (overwrite)
    r = neg ? b().neg(x) : x;
  else
    r = neg ? b().sub(load_adj(byte_off), x) : b().add(load_adj(byte_off), x);
  store_adj(byte_off, r);
}

// kCompensated BinaryRule (ColdCtx::exec_adj_accum): for each element n of the
// seed, in order, ta = -0.0 + rule and tb = -0.0 + rule, each folded into its
// active cell (a scalar operand and its cell take every element's term).
bool Emitter::lower_adj_fold_binary(const Op& op) {
  const ValueId da = in(op, 0), db = in(op, 1), va = in(op, 2), vb = in(op, 3),
                s = in(op, 5);
  const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
  if ((act_a && !has_cell(da)) || (act_b && !has_cell(db))) return false;
  const int64_t n = L(s), la = L(va), lb = L(vb);
  if (n < 1 || n > kMaxUnroll || (la != 1 && la != n) || (lb != 1 && lb != n))
    return false;
  if ((act_a && L(da) != la) || (act_b && L(db) != lb)) return false;
  const BinaryOp bop = (BinaryOp)(op.aux & 0xFFFFu);
  if (bop != BinaryOp::Add && bop != BinaryOp::Sub && bop != BinaryOp::Mul)
    return false;
  for (int64_t k = 0; k < n; ++k) {
    const int64_t ia = la == 1 ? 0 : k, ib = lb == 1 ? 0 : k;
    const auto fold = [&](ValueId cell, int64_t i, bool for_a) {
      const Value t = get(s, k);
      Value x = bop == BinaryOp::Mul
                    ? b().mul(t, for_a ? get(vb, ib) : get(va, ia))
                    : t;
      x = bop == BinaryOp::Sub && !for_a ? b().sub(cf(-0.0), x)
                                         : b().add(cf(-0.0), x);
      fold_cell_x(cell, x, i);
    };
    if (act_a) fold(da, ia, true);
    if (act_b) fold(db, ib, false);
  }
  return true;
}

// A compensated scalar UnaryRule whose rule unary_pullback_into computes:
// t = the rule added to -0.0, folded into the cell (h_adj_unary_fold at
// len 1).
bool Emitter::lower_adj_fold_unary(const Op& op) {
  const ValueId d = in(op, 0), x = in(op, 1), y = in(op, 2), s = in(op, 3);
  if (!has_cell(d) || (op.flags & kAdjOverwrite) || L(d) != 1 || L(x) != 1 ||
      L(y) != 1 || L(s) != 1)
    return false;
  const Value t = unary_pullback_into(
      (UnaryOp)(op.aux & 0xFFFFu), get(s), [&] { return cf(-0.0); },
      [&] { return get(x); }, [&] { return get(y); });
  if (!t.valid()) return false;
  fold_cell_x(d, t);
  return true;
}

void Emitter::fold_cell_x(ValueId cell, Value x, int64_t i) {
  const int64_t co = (coff(cell) + i) * 8,
                eo = comp_off(cell) < 0 ? -1 : comp_off(cell) + 8 * i;
  Value c = load_adj(co);
  if (eo < 0) {
    store_adj(co, b().add(c, x));
    return;
  }
  const mj::MemTag et = atag(eo / 8, eo / 8 + 1);
  Value e = b().load(Type::F64, A_, (int32_t)eo, et);
  fold_add(c, e, x);
  b().store(e, A_, (int32_t)eo, et);
  store_adj(co, c);
}

// A compensated TernaryRule (not LogMix) on scalars and distinct cells: the
// interpreter's AdjFmaFold (vm_adj_fma_fold) at len 1. Cell a gets
// -0.0 +/- s * b, cell b gets -0.0 +/- s * a and cell c gets -0.0 +/- s,
// folded in that order.
bool Emitter::lower_adj_fold_fma(const Op& op) {
  if ((AdjMode)op.sub != AdjMode::TernaryRule ||
      (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix || op.n_in < 8)
    return false;
  const ValueId da = in(op, 0), db = in(op, 1), dc = in(op, 2), va = in(op, 3),
                vb = in(op, 4), s = in(op, 7);
  const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u,
             act_c = (op.aux >> 18) & 1u;
  if ((act_a && !has_cell(da)) || (act_b && !has_cell(db)) ||
      (act_c && !has_cell(dc)))
    return false;
  if (L(s) != 1 || L(va) != 1 || L(vb) != 1) return false;
  if ((act_a && L(da) != 1) || (act_b && L(db) != 1) || (act_c && L(dc) != 1))
    return false;
  const int64_t ca = act_a ? coff(da) : -1, cb = act_b ? coff(db) : -2,
                cc = act_c ? coff(dc) : -3;
  if (ca == cb || ca == cc || cb == cc) return false;
  const bool neg_p = (op.aux & kRuleNegProduct) != 0,
             neg_c = (op.aux & kRuleNegAddend) != 0;
  const auto fold = [&](ValueId cell, Value other, bool neg) {
    const Value t = get(s);
    Value x = other.valid() ? b().mul(t, other) : t;
    x = neg ? b().sub(cf(-0.0), x) : b().add(cf(-0.0), x);
    fold_cell_x(cell, x);
  };
  if (act_a) fold(da, get(vb), neg_p);
  if (act_b) fold(db, get(va), neg_p);
  if (act_c) fold(dc, Value{}, neg_c);
  return true;
}

bool Emitter::lower_adj_accum(const Op& op) {
  if (op.flags & kCompensated) {
    if ((AdjMode)op.sub == AdjMode::BinaryRule)
      return lower_adj_fold_binary(op);
    if ((AdjMode)op.sub == AdjMode::UnaryRule) return lower_adj_fold_unary(op);
    return lower_adj_fold_fma(op);
  }
  const bool ow = (op.flags & kAdjOverwrite) != 0;
  switch ((AdjMode)op.sub) {
    case AdjMode::Whole:
    case AdjMode::Assign: {
      const ValueId d = in(op, 0), s = in(op, 1);
      if (!has_cell(d)) return false;
      const int64_t ld = L(d), ls = L(s);
      const bool assign = (AdjMode)op.sub == AdjMode::Assign;
      const int64_t c0 = coff(d) * 8;
      if (ld > kMaxUnroll || ls > kMaxUnroll || ld < 1 || ls < 1) return false;
      if (assign || ld == ls) {  // AdjWholeV (incl. scalar ld == ls == 1)
        if (assign && ls < ld) return false;
        for (int64_t k = 0; k < ld; ++k)
          acc_adj(c0 + 8 * k, get(s, k), ow || assign, false);
      } else if (ld == 1) {  // AdjWholeSum
        Value acc = ow ? cf(0.0) : load_adj(c0);
        for (int64_t k = 0; k < ls; ++k) acc = b().add(acc, get(s, k));
        store_adj(c0, acc);
      } else if (ls == 1) {  // AdjWholeBcast
        const Value x = get(s);
        for (int64_t k = 0; k < ld; ++k) acc_adj(c0 + 8 * k, x, ow, false);
      } else {
        return false;
      }
      return true;
    }
    case AdjMode::Lp: {
      const ValueId d = in(op, 0);
      if (!has_cell(d) || L(d) != 1) return false;
      const Value lpa = b().load(Type::F64, F_, fo::lp_adj, kFrameTag);
      acc_adj(coff(d) * 8, lpa, ow, false);
      return true;
    }
    case AdjMode::UnaryRule: {
      const ValueId d = in(op, 0), x = in(op, 1), y = in(op, 2), s = in(op, 3);
      if (!has_cell(d)) return false;
      const UnaryOp u = (UnaryOp)(op.aux & 0xFFFFu);
      const uint32_t uaux = op.aux >> 16;
      if (L(s) > 1 && L(d) == L(s) && L(x) == L(s) && L(y) == L(s) &&
          u == UnaryOp::Table && is_fast_table_op(uaux)) {
        const int64_t vn = L(s);
        const ValueId val_in = uaux == OP_LOG1M_EXP ? x : y;
        flush_range(voff(val_in), voff(val_in) + vn);
        flush_range(voff(s), voff(s) + vn);
        b().call(
            vtable_fn(uaux, true), mj::sig_of(&vtable_log_inv_logit_adj<false>),
            {b().add(V_, ci(voff(val_in) * 8)), b().add(V_, ci(voff(s) * 8)),
             adj_addr(coff(d) * 8), ci(vn), ci32(ow ? 1 : 0)},
            /*nomem=*/false);
        last_adj_ = LastAdj{};
        return true;
      }
      if (L(s) != 1 || L(d) != 1) return false;
      const int64_t c = coff(d) * 8;
      const Value rs = get(s);
      const auto add_delta = [&](Value delta) {
        store_adj(c, b().add(ow ? cf(0.0) : load_adj(c), delta));
        return true;
      };
      if (u == UnaryOp::Table &&
          (uaux == OP_LOG_INV_LOGIT || uaux == OP_LOG1M_INV_LOGIT)) {
        const auto ops = make_mj_ordinal_ops(
            b(), [this](std::initializer_list<Type> ts) { return block(ts); },
            [this] { return block({}, true); },
            [this](double c) { return cf(c); },
            [this](Value v) { return emit_exp_scalar(v); },
            [this](Value v) { return emit_log1p_scalar(v); },
            [this](Value v) { return emit_expm1_scalar(v); });
        return add_delta(b().mul(
            rs,
            log_inv_logit_slope_ops(ops, get(y), uaux == OP_LOG1M_INV_LOGIT)));
      }
      if (u == UnaryOp::Table &&
          (uaux == OP_LOG1M_EXP || uaux == OP_INV_CLOGLOG)) {
        const void* fn = uaux == OP_LOG1M_EXP
                             ? (const void*)&ordinal_log1m_exp_delta
                             : (const void*)&inv_cloglog_delta_pure;
        return add_delta(call_nomem(fn, kSigBinary, {get(x), rs}));
      }
      const Value r = unary_pullback_into(
          u, rs, [&] { return ow ? cf(0.0) : load_adj(c); },
          [&] { return get(x); }, [&] { return get(y); });
      if (r.valid()) {
        store_adj(c, r);
        return true;
      }
      const Value rx = get(x), ry = get(y);
      const Value rc =
          call_helper(unary_pb_fn(op.aux),
                      Sig{Type::I32,
                          {Type::I64, Type::I32, Type::I32, Type::F64,
                           Type::F64, Type::F64, Type::I64},
                          0b1000001},
                      {F_, ci32((int32_t)op.aux), ci32(ow ? 1 : 0), rx, ry, rs,
                       adj_addr(c)});
      check_rc(rc);
      return true;
    }
    case AdjMode::BinaryRule: {
      const ValueId da = in(op, 0), db = in(op, 1), va = in(op, 2),
                    vb = in(op, 3), vy = in(op, 4), s = in(op, 5);
      const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
      if ((act_a && !has_cell(da)) || (act_b && !has_cell(db))) return false;
      const int64_t ca = act_a ? coff(da) * 8 : -1,
                    cb = act_b ? coff(db) * 8 : -1;
      const BinaryOp bop = (BinaryOp)(op.aux & 0xFFFFu);
      const int64_t n = L(s);
      const bool simple =
          bop == BinaryOp::Add || bop == BinaryOp::Sub || bop == BinaryOp::Mul;
      if (n >= 1 && n <= kMaxUnroll && simple && (L(va) == 1 || L(va) == n) &&
          (L(vb) == 1 || L(vb) == n) &&
          (n > 1 || ((!act_a || L(da) == 1) && (!act_b || L(db) == 1)))) {
        // vm_adj_bin_gen, one element at a time.
        const int64_t sa = L(va) == 1 ? 0 : 1, sb = L(vb) == 1 ? 0 : 1;
        for (int64_t k = 0; k < n; ++k) {
          const Value t = get(s, k);
          Value pa = t, pb = t;
          if (bop == BinaryOp::Mul) {
            if (ca >= 0) pa = b().mul(t, get(vb, k * sb));
            if (cb >= 0) pb = b().mul(t, get(va, k * sa));
          }
          if (ca >= 0) acc_adj(ca + 8 * k * sa, pa, ow, false);
          if (cb >= 0) acc_adj(cb + 8 * k * sb, pb, ow, bop == BinaryOp::Sub);
        }
        return true;
      }
      if (L(s) != 1 || L(va) != 1 || L(vb) != 1) return false;
      if ((act_a && L(da) != 1) || (act_b && L(db) != 1)) return false;
      // Match vm_adj_bin_gen's ow path (incl. signed zero when t == +-0.0).
      const auto into = [&](int64_t c, Value x, bool neg = false) {
        if (ow)
          store_adj(c, b().add(cf(0.0), neg ? b().sub(cf(-0.0), x) : x));
        else
          acc_adj(c, x, false, neg);
      };
      if (bop == BinaryOp::MultiplyLog || bop == BinaryOp::Div) {
        const Value t = get(s);
        Value pa, pb;
        emit_binary_partials(
            b(), Type::F64, [this](double c) { return cf(c); }, bop, op.law, t,
            [&] { return get(va); }, [&] { return get(vb); },
            [&] { return get(vy); },
            [&](Value rb) {
              return call_nomem((const void*)&std_log_pure, kSigUnary, {rb});
            },
            ca >= 0 ? &pa : nullptr, cb >= 0 ? &pb : nullptr, nullptr);
        if (ca >= 0) into(ca, pa);
        if (cb >= 0) into(cb, pb);
        return true;
      }
      if (!(ca >= 0 && ca == cb)) {
        if (bop == BinaryOp::Fmax || bop == BinaryOp::Fmin) {
          const Value t = get(s), ra = get(va), rb = get(vb);
          emit_extremum_pullback(
              b(), Type::F64, [this](double c) { return cf(c); },
              bop == BinaryOp::Fmax, op.law, ra, rb, t, ca >= 0, cb >= 0,
              [&] { return ow ? cf(0.0) : load_adj(ca); },
              [&] { return ow ? cf(0.0) : load_adj(cb); },
              [&](Value x) { store_adj(ca, x); },
              [&](Value x) { store_adj(cb, x); });
          return true;
        }
        if (bop == BinaryOp::Pow) {
          const Value t = get(s), ra = get(va), rb = get(vb), ry = get(vy);
          const Value p_ca = ca >= 0 ? adj_addr(ca) : ci(0);
          const Value p_cb = cb >= 0 ? adj_addr(cb) : ci(0);
          emit_pow_pullback(
              b(), [this] { return block(); },
              [this] { return block({}, true); },
              [this](double c) { return cf(c); }, ra, rb, ry, t, ca >= 0,
              cb >= 0, [&](Value x) { into(ca, x); },
              [&](Value x) { into(cb, x); },
              [&](Value a) {
                return call_nomem((const void*)&std_log_pure, kSigUnary, {a});
              },
              [&] {
                b().call((const void*)&h_pow_pb1, mj::sig_of(&h_pow_pb1),
                         {p_ca, p_cb, ra, rb, ry, t, ci32((int32_t)op.law),
                          ci32(ow ? 1 : 0)});
              });
          last_adj_ = LastAdj{};
          return true;
        }
        if (bop == BinaryOp::LogDiffExp) {
          const Value t = get(s), ra = get(va), rb = get(vb);
          const auto ops = make_mj_lde_ops(
              b(), [this](std::initializer_list<Type> ts) { return block(ts); },
              [this] { return block({}, true); },
              [this](double c) { return cf(c); });
          log_diff_exp_rule_ops(
              ops, t, ra, rb, ca >= 0, cb >= 0,
              [&](Value x) { into(ca, x, true); },
              [&](Value x) { into(cb, x, true); });
          return true;
        }
        if (bop == BinaryOp::Lbeta) {
          const Value t = get(s), ra = get(va), rb = get(vb);
          const auto dg = [&](Value v) {
            return call_nomem((const void*)&digamma_pure, kSigUnary, {v});
          };
          const Value dab = dg(b().add(ra, rb));
          if (ca >= 0) into(ca, b().mul(t, b().sub(dg(ra), dab)));
          if (cb >= 0) into(cb, b().mul(t, b().sub(dg(rb), dab)));
          return true;
        }
      }
      auto rule = std::make_unique<BinRule>(BinRule{
          ca >= 0 ? ca / 8 : -1, cb >= 0 ? cb / 8 : -1, voff(va), voff(vb),
          voff(vy), voff(s), (uint8_t)bop, op.law, (uint8_t)(ow ? 1 : 0)});
      const Value rc = call_helper(binary_pb_fn((uint32_t)bop), kSigFrameSlot,
                                   {F_, ptr(rule.get())});
      code_.bin_rules.push_back(std::move(rule));
      check_rc(rc);
      return true;
    }
    case AdjMode::TernaryRule: {  // vm_adj_fma_rule
      if ((TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix) return false;
      const ValueId da = in(op, 0), db = in(op, 1), dc = in(op, 2);
      const ValueId va = in(op, 3), vb = in(op, 4), s = in(op, 7);
      const bool act[3] = {((op.aux >> 16) & 1u) != 0,
                           ((op.aux >> 17) & 1u) != 0,
                           ((op.aux >> 18) & 1u) != 0};
      const ValueId cells[3] = {da, db, dc};
      for (int q = 0; q < 3; ++q)
        if (act[q] && (!has_cell(cells[q]) || L(cells[q]) != 1)) return false;
      if (L(s) != 1 || L(va) != 1 || L(vb) != 1 || L(in(op, 5)) != 1)
        return false;
      const bool neg_p = (op.aux & kRuleNegProduct) != 0;
      const bool neg_c = (op.aux & kRuleNegAddend) != 0;
      const Value t = get(s);
      if (act[0]) acc_adj(coff(cells[0]) * 8, b().mul(t, get(vb)), ow, neg_p);
      if (act[1]) acc_adj(coff(cells[1]) * 8, b().mul(t, get(va)), ow, neg_p);
      if (act[2]) acc_adj(coff(cells[2]) * 8, t, ow, neg_c);
      return true;
    }
    default:
      return false;
  }
}

// AdjAccum.Index and AdjAccum.InsertPull (1-D or multi-index scalar).
bool Emitter::lower_adj_indexed(const Op& op) {
  if (op.flags & kCompensated) return false;
  const bool pull = (AdjMode)op.sub == AdjMode::InsertPull;
  const ValueId d = in(op, 0);
  if (!has_cell(d)) return false;
  if (!pull) {
    // adj[d + flat_index] += vals[src]
    if (op.n_in < 3 || L(in(op, 1)) != 1) return false;
    const int64_t size = L(d);
    Value idx;
    if (op.n_in == 3 && (m_.type(d).rank == 1 || L(in(op, 2)) == 1)) {
      if (const int64_t k = const_index(in(op, 2), size); k >= 0) {
        acc_adj((coff(d) + k) * 8, get(in(op, 1)), false, false);
        return true;
      }
      idx = iv_in_range(in(op, 2), size);
    }
    if (!idx.valid()) idx = emit_flat_index(op, 2, op.n_in - 2, m_.type(d));
    const Value x = get(in(op, 1));
    const ElemAddr a = elem_addr(A_, coff(d), idx);
    const mj::MemTag t = atag_idx(d);
    const Value old = b().load_idx(Type::F64, a.base, a.idx, 3, t);
    b().store_idx(b().add(old, x), a.base, a.idx, 3, t);
    last_adj_ = LastAdj{};
    return true;
  }
  // cv[0] += cx[at]; cx[at] = 0 (flat_index, non-run, non-vector-index)
  const ValueId xp = in(op, 1);
  if (!has_cell(xp) || op.n_in < 3 || L(d) != 1) return false;
  if (op.law & kInsertRun) return false;
  if (op.n_in == 3 && m_.type(in(op, 2)).rank >= 1) return false;
  const auto& t = m_.type(xp);
  const int64_t size = L(xp);
  if (op.n_in == 3 && (t.rank == 1 || L(in(op, 2)) == 1)) {
    if (const int64_t k = const_index(in(op, 2), size); k >= 0) {
      const Value cx = load_adj((coff(xp) + k) * 8);
      const Value cv = b().add(load_adj(coff(d) * 8), cx);
      store_adj(coff(d) * 8, cv);
      store_adj((coff(xp) + k) * 8, cf(0.0));  // cx[at] = +0.0
      last_adj_ = LastAdj{};
      return true;
    }
  }
  const Value at = emit_flat_index(op, 2, op.n_in - 2, t);
  const ElemAddr a = elem_addr(A_, coff(xp), at);
  const mj::MemTag xtag = atag_idx(xp);
  const Value cx = b().load_idx(Type::F64, a.base, a.idx, 3, xtag);
  const Value cv = b().add(load_adj(coff(d) * 8), cx);
  store_adj(coff(d) * 8, cv);
  b().store_idx(cf(0.0), a.base, a.idx, 3, xtag);  // cx[at] = +0.0
  last_adj_ = LastAdj{};
  return true;
}

// ---------------------------------------------------------------------------
// The f64 tape
// ---------------------------------------------------------------------------

// Past kTapeInline elements a push or pop goes through memory: a long
// value is one h_copy, and a pop writes its scalars to their slots rather
// than to the environment, which would otherwise hold hundreds of them.
constexpr int64_t kTapeInline = 64;

Value Emitter::tape_room(int64_t total) {
  if (tape_credit_.f64 >= total) {
    tape_credit_.f64 -= total;
    return getk(kKeyTapeTop);
  }
  tape_credit_.f64 = 0;
  reserve_tape(0, total);
  return getk(kKeyTapeTop);
}

void Emitter::push_tape_f64(Value x) {
  const Value t = tape_room(1);
  b().store(x, b().add(getk(kKeyTapeBase), b().shl(t, ci(3))), 0, kTapeTag);
  putk(kKeyTapeTop, b().add(t, ci(1)));
}

bool Emitter::lower_push_f64(const Op& op) {
  int64_t total = 0;
  for (int k = 0; k < op.n_in; ++k) total += L(in(op, k));
  if (total >= (1ll << 28)) return false;
  const bool big = total > kTapeInline;
  const Value t = tape_room(total);
  const Value at = b().add(getk(kKeyTapeBase), b().shl(t, ci(3)));
  int64_t pos = 0;
  for (int k = 0; k < op.n_in; ++k) {
    const ValueId v = in(op, k);
    if (big && L(v) > kMaxUnroll) {
      flush_range(voff(v), voff(v) + L(v));
      call_pure(
          (const void*)&h_copy, mj::sig_of(&h_copy),
          {b().add(at, ci(pos * 8)), b().add(V_, ci(voff(v) * 8)), ci(L(v))});
      pos += L(v);
      continue;
    }
    for (int64_t j = 0; j < L(v); ++j, ++pos)
      b().store(get(v, j), at, (int32_t)(pos * 8), kTapeTag);
  }
  putk(kKeyTapeTop, b().add(t, ci(total)));
  return true;
}

bool Emitter::lower_pop_f64(const Op& op) {
  const bool read = op.kind == OpKind::TapeReadF64;
  int64_t total = 0;
  for (int k = 0; k < op.n_out; ++k) total += L(out(op, k));
  if (total == 0) return true;
  if (total >= (1ll << 28)) return false;
  const bool big = total > kTapeInline;
  const int64_t key = read ? kKeyTapeCur : kKeyTapeTop;
  const Value pos = getk(key);
  emit_in_cold(b(), branch_cold(b().cmp(Cond::Lt, pos, ci(total))), false,
               [&] { emit_throw_tape_underflow(0); });
  const Value np = b().sub(pos, ci(total));
  putk(key, np);
  const Value at = b().add(getk(kKeyTapeBase), b().shl(np, ci(3)));
  int64_t p = 0;
  for (int k = 0; k < op.n_out; ++k) {
    const ValueId y = out(op, k);
    if (!big) {
      for (int64_t j = 0; j < L(y); ++j, ++p)
        put(y, j, b().load(Type::F64, at, (int32_t)(p * 8), kTapeTag));
      continue;
    }
    forget_value(y);  // overwritten in memory below
    if (L(y) > kMaxUnroll) {
      call_pure(
          (const void*)&h_copy, mj::sig_of(&h_copy),
          {b().add(V_, ci(voff(y) * 8)), b().add(at, ci(p * 8)), ci(L(y))});
      p += L(y);
      continue;
    }
    // y's slots may lie past the 32-bit displacement: address from y.
    const Value dst = b().add(V_, ci(voff(y) * 8));
    for (int64_t j = 0; j < L(y); ++j, ++p)
      b().store(b().load(Type::F64, at, (int32_t)(p * 8), kTapeTag), dst,
                (int32_t)(j * 8), vtag(voff(y) + j, voff(y) + j + 1));
  }
  return true;
}

// ---------------------------------------------------------------------------
// Kernel calls
// ---------------------------------------------------------------------------

// On the function's first run in a frame (ctx_bound bit fn), stores the
// call-invariant fields of the contexts that the fast kernel calls use. A
// function past bit 63 stores them on every run. lower_kernel adds the
// calls to the list after this code is emitted; h_fill_ctxs reads it at
// run time.
void Emitter::emit_fill_ctxs() {
  auto c = std::make_unique<CtxFill>();
  c->fn = fn_idx_;
  fill_ = c.get();
  code_.fills.push_back(std::move(c));
  const mj::Block fill = block({}, true), cont = block();
  if (fn_idx_ < 64) {
    const Value bound = b().load(Type::I64, F_, fo::ctx_bound, kFrameTag);
    const Value bit = b().band(bound, ci((int64_t)(1ull << fn_idx_)));
    b().br_cond(b().cmp(Cond::Eq, bit, ci(0)), fill, {}, cont, {});
  } else {
    b().br(fill);
  }
  b().set_block(fill);
  const Value rc = b().call((const void*)&h_fill_ctxs, mj::sig_of(&h_fill_ctxs),
                            {F_, ptr(fill_)});
  check_rc(rc);
  b().br(cont);
  b().set_block(cont);
}

// The index in frame.ctxs of kernel-call op oi's own context: after the
// per-site contexts, in module op order (kernel_call_ops, bind_sites).
uint32_t Emitter::kernel_ops_total() {
  op_ctx(OpId{0});
  return n_op_ctxs_;
}

uint32_t Emitter::op_ctx(OpId oi) {
  if (op_ctx_.empty()) {
    op_ctx_.assign(m_.num_ops(), kNone);
    uint32_t n = 0;
    for (uint32_t k = 0; k < (uint32_t)m_.num_ops(); ++k) {
      const Op o = m_.op(OpId{k});
      if (o.kind == OpKind::CallKernel || o.kind == OpKind::Rng)
        op_ctx_[k] = n++;
    }
    n_op_ctxs_ = n;
  }
  return (uint32_t)m_.sites.size() + op_ctx_[oi.v];
}

void Emitter::set_src(KernelSlot& k, int q, ValueId v) {
  k.in_src[q] = 0;
  k.in_aux[q] = 0;
  if (v.v >= code_.source.size() || code_.source[v.v] < 0) return;
  const Op sop = m_.op(OpId{(uint32_t)code_.source[v.v]});
  k.in_src[q] = sop.kind == OpKind::Const ? 1 : 2;
  k.in_aux[q] = sop.aux;
}

bool Emitter::emit_dyn_helper(OpId oi) {
  const Op op = m_.op(oi);
  flush();
  forget_frame();
  tape_credit_ = {};
  last_adj_ = LastAdj{};
  const Value rc = b().call((const void*)&h_dyn_op, mj::sig_of(&h_dyn_op),
                            {F_, ci32((int32_t)fn_idx_), ci32((int32_t)oi.v)});
  check_rc(rc);
  for (int k = 0; k < op.n_out; ++k) {
    const ValueId ov = out(op, k);
    forget_range(voff(ov), voff(ov) + slot_len(ov));
  }
  return true;
}

bool Emitter::lower_dyn_dim(const Op& op) {
  if (op.n_in != 1 || op.n_out != 1) return false;
  const ValueId base = in(op, 0), y = out(op, 0);
  if (!is_dyn(base)) {
    const int32_t d = m_.type(base).dims[op.aux];
    put(y, 0, cf((double)d), ci32(d), true);
    return true;
  }
  const Value slot = b().add(V_, ci(voff(base) * 8));
  const Value rank = b().load(Type::I32, slot, 24, {});
  emit_in_cold(
      b(), branch_cold(b().cmp(Cond::Ule, rank, ci32((int32_t)op.aux))), true,
      [&] {
        store_cold_lp();
        b().call((const void*)&h_throw_range, mj::sig_of(&h_throw_range), {F_});
      });
  const int32_t dim_off = op.aux < 4
                              ? (8 + static_cast<int32_t>(op.aux) * 4)
                              : (32 + static_cast<int32_t>(op.aux - 4) * 4);
  const Value dim = b().load(Type::I32, slot, dim_off, {});
  put(y, 0, b().i32_to_f64(dim), dim, true);
  return true;
}

bool Emitter::lower_dyn_load(OpId oi, const Op& op) {
  if (op.n_in < 2 || op.n_out != 1) return false;
  const ValueId base = in(op, 0), y = out(op, 0);
  if (!is_dyn(base) || op.n_in > 5) return emit_dyn_helper(oi);
  const int rank_n = op.n_in - 1;
  const Value slot = b().add(V_, ci(voff(base) * 8));
  const Value data_ptr = b().load(Type::I64, slot, 0, {});
  const Value rank = b().load(Type::I32, slot, 24, {});
  Value ok = b().band(b().cmp(Cond::Ne, data_ptr, ci(0)),
                      b().cmp(Cond::Eq, rank, ci32(rank_n)));
  Value idxs[4], dims[4];
  for (int k = 0; k < rank_n; ++k) {
    const ValueId iv = in(op, 1 + k);
    dims[k] = b().sext(b().load(Type::I32, slot, (int32_t)(8 + k * 4), {}));
    Value i32;
    if (get_exact_int(iv, 0, &i32)) {
      idxs[k] = b().sext(i32);
    } else {
      const Value raw = get(iv, 0);
      const Value conv = b().f64_to_i32(raw);
      ok = b().band(ok, b().cmp(Cond::Eq, b().i32_to_f64(conv), raw));
      idxs[k] = b().sext(conv);
    }
    ok = b().band(ok, b().band(b().cmp(Cond::Ge, idxs[k], ci(0)),
                               b().cmp(Cond::Lt, idxs[k], dims[k])));
  }
  const mj::Block slow = block({}, true), fast = block(), done = block();
  b().br_cond(ok, fast, {}, slow, {});
  b().set_block(slow);
  const Env saved = env_;
  flush();
  forget_frame();
  const Value rc = b().call((const void*)&h_dyn_op, mj::sig_of(&h_dyn_op),
                            {F_, ci32((int32_t)fn_idx_), ci32((int32_t)oi.v)});
  check_rc(rc);
  b().br(done, {});
  b().set_block(fast);
  env_ = saved;
  const bool mat_leaf = m_.type(base).has(kMatrixLeaf);
  const int outer = mat_leaf ? (rank_n - 2) : rank_n;
  Value off = ci(0);
  for (int k = 0; k < outer; ++k)
    off = (k == 0) ? idxs[k] : b().add(b().mul(off, dims[k]), idxs[k]);
  if (mat_leaf) {
    const Value r = dims[rank_n - 2];
    const Value c = dims[rank_n - 1];
    const Value mat_off =
        b().add(idxs[rank_n - 2], b().mul(idxs[rank_n - 1], r));
    off =
        (outer == 0) ? mat_off : b().add(b().mul(off, b().mul(r, c)), mat_off);
  }
  const Value bits = b().load_idx(Type::I64, data_ptr, off, 3, {});
  forget_value(y);
  b().store(bits, b().add(V_, ci(voff(y) * 8)), 0, {});
  b().br(done, {});
  b().set_block(done);
  env_ = saved;
  forget_value(y);
  return true;
}

bool Emitter::lower_dyn_store(OpId oi, const Op& op) {
  if (op.law != 0 || op.n_in < 3 || op.n_in > 6 || op.n_out != 1)
    return emit_dyn_helper(oi);
  const ValueId base = in(op, 0), val_v = in(op, op.n_in - 1), y = out(op, 0);
  if (!is_dyn(base) || !is_dyn(y)) return emit_dyn_helper(oi);
  auto root_of = [&](ValueId v) {
    uint32_t r = v.v;
    while (r < m_.storage_of.size() && m_.storage_of[r] != r)
      r = m_.storage_of[r];
    return r;
  };
  const uint32_t rb = root_of(base), ry = root_of(y);
  if (rb != ry) return emit_dyn_helper(oi);
  const uint32_t dst_home = ry + 1;
  const int rank_n = op.n_in - 2;
  const Value slot = b().add(V_, ci(voff(base) * 8));
  const Value data_ptr = b().load(Type::I64, slot, 0, {});
  const Value rank = b().load(Type::I32, slot, 24, {});
  const Value home = b().load(Type::I32, slot, 28, {});
  Value ok = b().band(b().band(b().cmp(Cond::Ne, data_ptr, ci(0)),
                               b().cmp(Cond::Eq, rank, ci32(rank_n))),
                      b().cmp(Cond::Eq, home, ci32((int32_t)dst_home)));
  Value idxs[4], dims[4];
  for (int k = 0; k < rank_n; ++k) {
    const ValueId iv = in(op, 1 + k);
    dims[k] = b().sext(b().load(Type::I32, slot, (int32_t)(8 + k * 4), {}));
    Value i32;
    if (get_exact_int(iv, 0, &i32)) {
      idxs[k] = b().sext(i32);
    } else {
      const Value raw = get(iv, 0);
      const Value conv = b().f64_to_i32(raw);
      ok = b().band(ok, b().cmp(Cond::Eq, b().i32_to_f64(conv), raw));
      idxs[k] = b().sext(conv);
    }
    ok = b().band(ok, b().band(b().cmp(Cond::Ge, idxs[k], ci(0)),
                               b().cmp(Cond::Lt, idxs[k], dims[k])));
  }
  const mj::Block slow = block({}, true), fast = block(), done = block();
  b().br_cond(ok, fast, {}, slow, {});
  b().set_block(slow);
  const Env saved = env_;
  flush();
  forget_frame();
  const Value rc = b().call((const void*)&h_dyn_op, mj::sig_of(&h_dyn_op),
                            {F_, ci32((int32_t)fn_idx_), ci32((int32_t)oi.v)});
  check_rc(rc);
  b().br(done, {});
  b().set_block(fast);
  env_ = saved;
  const bool mat_leaf = m_.type(base).has(kMatrixLeaf);
  const int outer = mat_leaf ? (rank_n - 2) : rank_n;
  Value off = ci(0);
  for (int k = 0; k < outer; ++k)
    off = (k == 0) ? idxs[k] : b().add(b().mul(off, dims[k]), idxs[k]);
  if (mat_leaf) {
    const Value r = dims[rank_n - 2];
    const Value c = dims[rank_n - 1];
    const Value mat_off =
        b().add(idxs[rank_n - 2], b().mul(idxs[rank_n - 1], r));
    off =
        (outer == 0) ? mat_off : b().add(b().mul(off, b().mul(r, c)), mat_off);
  }
  const Value wval = get(val_v, 0);
  b().store_idx(wval, data_ptr, off, 3, {});
  if (voff(base) != voff(y)) {
    const Value yslot = b().add(V_, ci(voff(y) * 8));
    for (int32_t q = 0; q < 8; ++q)
      b().store(b().load(Type::I64, slot, q * 8, {}), yslot, q * 8, {});
  }
  b().br(done, {});
  b().set_block(done);
  env_ = saved;
  forget_value(y);
  return true;
}

bool Emitter::lower_dyn_adj_elem(OpId oi, const Op& op, AdjMode dm) {
  auto emit_slow = [&] {
    flush();
    forget_frame();
    tape_credit_ = {};
    last_adj_ = LastAdj{};
    const Value rc =
        b().call((const void*)&h_dyn_op, mj::sig_of(&h_dyn_op),
                 {F_, ci32((int32_t)fn_idx_), ci32((int32_t)oi.v)});
    check_rc(rc);
  };
  auto check_idx_and_off = [&](Value slot, Value data_ptr, int idx_first,
                               int rank_n, bool mat_leaf, Value* out_ok,
                               Value* out_off) {
    const Value rank = b().load(Type::I32, slot, 24, {});
    Value ok = b().band(b().cmp(Cond::Ne, data_ptr, ci(0)),
                        b().cmp(Cond::Eq, rank, ci32(rank_n)));
    Value idxs[4], dims[4];
    for (int k = 0; k < rank_n; ++k) {
      const ValueId iv = in(op, idx_first + k);
      dims[k] = b().sext(b().load(Type::I32, slot, (int32_t)(8 + k * 4), {}));
      Value i32;
      if (get_exact_int(iv, 0, &i32)) {
        idxs[k] = b().sext(i32);
      } else {
        const Value raw = get(iv, 0);
        const Value conv = b().f64_to_i32(raw);
        ok = b().band(ok, b().cmp(Cond::Eq, b().i32_to_f64(conv), raw));
        idxs[k] = b().sext(conv);
      }
      ok = b().band(ok, b().band(b().cmp(Cond::Ge, idxs[k], ci(0)),
                                 b().cmp(Cond::Lt, idxs[k], dims[k])));
    }
    const int outer = mat_leaf ? (rank_n - 2) : rank_n;
    Value off = ci(0);
    for (int k = 0; k < outer; ++k)
      off = (k == 0) ? idxs[k] : b().add(b().mul(off, dims[k]), idxs[k]);
    if (mat_leaf) {
      const Value r = dims[rank_n - 2];
      const Value c = dims[rank_n - 1];
      const Value mat_off =
          b().add(idxs[rank_n - 2], b().mul(idxs[rank_n - 1], r));
      off = (outer == 0) ? mat_off
                         : b().add(b().mul(off, b().mul(r, c)), mat_off);
    }
    *out_ok = ok;
    *out_off = off;
  };
  if (dm == AdjMode::DynLoadPull) {
    if (op.n_in < 4 || op.n_in > 7) return emit_dyn_helper(oi);
    const ValueId base_v = in(op, 0), base_p = in(op, 1), dy_v = in(op, 2);
    if (!has_cell(base_v) || !is_dyn(base_p)) return emit_dyn_helper(oi);
    const int rank_n = op.n_in - 3;
    const Value aslot = adj_addr(coff(base_v) * 8);
    const Value pslot = b().add(V_, ci(voff(base_p) * 8));
    const Value adata = b().load(Type::I64, aslot, 0, {});
    const Value arank = b().load(Type::I32, aslot, 24, {});
    const Value pdata = b().load(Type::I64, pslot, 0, {});
    Value ok, off;
    check_idx_and_off(pslot, pdata, 3, rank_n, m_.type(base_p).has(kMatrixLeaf),
                      &ok, &off);
    ok = b().band(ok, b().band(b().cmp(Cond::Ne, adata, ci(0)),
                               b().cmp(Cond::Eq, arank, ci32(rank_n))));
    for (int k = 0; k < rank_n; ++k) {
      const Value ad = b().load(Type::I32, aslot, (int32_t)(8 + k * 4), {});
      const Value pd = b().load(Type::I32, pslot, (int32_t)(8 + k * 4), {});
      ok = b().band(ok, b().cmp(Cond::Eq, ad, pd));
    }
    const mj::Block slow = block({}, true), fast = block(), done = block();
    b().br_cond(ok, fast, {}, slow, {});
    b().set_block(slow);
    const Env saved = env_;
    emit_slow();
    b().br(done, {});
    b().set_block(fast);
    env_ = saved;
    const Value cur = b().load_idx(Type::F64, adata, off, 3, {});
    b().store_idx(b().add(cur, get(dy_v, 0)), adata, off, 3, {});
    b().br(done, {});
    b().set_block(done);
    env_ = saved;
    last_adj_ = LastAdj{};
    return true;
  }
  if (dm == AdjMode::DynStorePull) {
    if (op.n_in < 3 || op.n_in > 6) return emit_dyn_helper(oi);
    const ValueId val_v = in(op, 0), src_v = in(op, 1);
    if (!has_cell(val_v) || !is_dyn(src_v)) return emit_dyn_helper(oi);
    if ((op.law & kDynStorePullFromCell) && !has_cell(src_v))
      return emit_dyn_helper(oi);
    const int rank_n = op.n_in - 2;
    const Value sslot = (op.law & kDynStorePullFromCell)
                            ? adj_addr(coff(src_v) * 8)
                            : b().add(V_, ci(voff(src_v) * 8));
    const Value sdata = b().load(Type::I64, sslot, 0, {});
    Value ok, off;
    check_idx_and_off(sslot, sdata, 2, rank_n, m_.type(src_v).has(kMatrixLeaf),
                      &ok, &off);
    const mj::Block slow = block({}, true), fast = block(), done = block();
    b().br_cond(ok, fast, {}, slow, {});
    b().set_block(slow);
    const Env saved = env_;
    emit_slow();
    b().br(done, {});
    b().set_block(fast);
    env_ = saved;
    const Value sv = b().load_idx(Type::F64, sdata, off, 3, {});
    const Value vadj = adj_addr(coff(val_v) * 8);
    b().store(b().add(b().load(Type::F64, vadj, 0, {}), sv), vadj, 0, {});
    b().br(done, {});
    b().set_block(done);
    env_ = saved;
    last_adj_ = LastAdj{};
    return true;
  }
  if (dm == AdjMode::DynZeroSlot) {
    if (op.n_in < 2 || op.n_in > 5) return emit_dyn_helper(oi);
    const ValueId base_v = in(op, 0);
    if (!has_cell(base_v) || !is_dyn(base_v)) return emit_dyn_helper(oi);
    const int rank_n = op.n_in - 1;
    const Value aslot = adj_addr(coff(base_v) * 8);
    const Value adata = b().load(Type::I64, aslot, 0, {});
    Value ok, off;
    check_idx_and_off(aslot, adata, 1, rank_n, m_.type(base_v).has(kMatrixLeaf),
                      &ok, &off);
    const mj::Block slow = block({}, true), fast = block(), done = block();
    b().br_cond(ok, fast, {}, slow, {});
    b().set_block(slow);
    const Env saved = env_;
    emit_slow();
    b().br(done, {});
    b().set_block(fast);
    env_ = saved;
    b().store_idx(cf(0.0), adata, off, 3, {});
    b().br(done, {});
    b().set_block(done);
    env_ = saved;
    last_adj_ = LastAdj{};
    return true;
  }
  return emit_dyn_helper(oi);
}

bool Emitter::lower_kernel(OpId oi, const Op& op) {
  if (op_has_dyn(op)) return emit_dyn_helper(oi);
  if (op.sub > (uint16_t)KernelCall::BackwardRead) return false;
  if ((op.flags & kCompensated) && op.sub < (uint16_t)KernelCall::BackwardPop)
    return false;
  if (op.aux >= m_.sites.size()) return false;
  const KernelSite& site = m_.sites[op.aux];
  auto ks = std::make_unique<KernelSlot>();
  KernelSlot& k = *ks;
  k.site = op.aux;
  k.call = (uint8_t)op.sub;
  k.unit_seed = (uint8_t)((site.unit_seed ? kCtxUnitSeed : 0) |
                          ((op.flags & kAdjOverwrite) ? kCtxAdjOverwrite : 0));
  k.scratch_len = site.scratch_len;
  k.out2_off = -1;
  k.out2_len = 0;
  k.out_adj = -1;
  k.out_adj_len = 0;
  k.out2_adj = -1;
  const bool backward = op.sub >= (uint16_t)KernelCall::BackwardPop;
  const auto set_in = [&](int q, ValueId val, int64_t adj, int64_t adj_len) {
    k.in_off[q] = voff(val);
    k.in_len[q] = L(val);
    set_src(k, q, val);
    k.in_adj[q] = adj;
    k.in_adj_len[q] = adj_len;
  };
  if (!backward) {
    if (op.n_in > 6) {
      emit_throw_logic("StanLIR: a kernel takes at most 6");
      return true;
    }
    k.n = op.n_in;
    for (int q = 0; q < k.n; ++q) set_in(q, in(op, q), -1, 0);
    k.out_off = op.n_out >= 1 ? voff(out(op, 0)) : 0;
    k.out_len = op.n_out >= 1 ? L(out(op, 0)) : 0;
    if (op.n_out > 1) {
      k.out2_off = voff(out(op, 1));
      k.out2_len = L(out(op, 1));
    }
  } else {
    const int n = op.law;
    if (n > 6 || op.n_in < 2 * n) return false;
    const int k_out = (op.n_in - 2 * n) / 2;
    k.n = n;
    for (int q = 0; q < n; ++q) {
      const ValueId orig = in(op, q);
      const bool receives = has_cell(orig) && ((site.adjoint_mask >> q) & 1u);
      set_in(q, in(op, n + q), receives ? coff(orig) : -1, L(orig));
    }
    const ValueId out0 = in(op, 2 * n), val0 = in(op, 2 * n + k_out);
    k.out_off = voff(val0);
    k.out_len = L(val0);
    k.out_adj_len = L(out0);
    if (has_cell(out0)) k.out_adj = coff(out0);
    if (k_out > 1) {
      const ValueId out1 = in(op, 2 * n + 1), val1 = in(op, 2 * n + k_out + 1);
      k.out2_off = voff(val1);
      k.out2_len = L(val1);
      if (has_cell(out1) && L(out1) > 0) k.out2_adj = coff(out1);
    }
  }
  if (op.flags & kCompensated) {
    // exec_kernel_fold's list.
    k.n_fold =
        collect_fold_cells(site.adjoint_mask, std::min<int>(op.law, op.n_in),
                           k.fold, [&](int q, FoldCell& c) {
                             const ValueId v = in(op, q);
                             const int64_t e = comp_off(v);
                             if (e < 0) return false;
                             c = FoldCell{coff(v), e / 8, L(v)};
                             return true;
                           });
    if (k.n_fold < 0) {
      emit_throw_logic("StanLIR: too many compensated kernel inputs");
      return true;
    }
    k.fold_direct = kernel_fold_direct_eligible(site, k.n_fold);
  }
  // The kernel reads its inputs in memory and writes its outputs there.
  flush();
  forget_frame();
  last_adj_ = LastAdj{};
  const auto after = [&] {
    if (!backward)
      for (int q = 0; q < op.n_out; ++q) forget_value(out(op, q));
    ++st_.kernel_calls;
  };
  // The fast path calls the site's entry with the op's own context, which
  // h_fill_ctxs filled; only the output adjoints and the scratch change
  // from call to call. A compensated call, scratch in a call other than a
  // saving forward or a popping backward (the pairs that lowering emits for
  // scratch), or a state-stack site goes through h_kernel, which sets up the
  // context on every call.
  const bool scratch_ok = k.scratch_len == 0 ||
                          op.sub == (uint16_t)KernelCall::ForwardSaveScratch ||
                          op.sub == (uint16_t)KernelCall::BackwardPop;
  const bool fast =
      fill_ != nullptr && k.n_fold == 0 && scratch_ok && !site.state_stack;
  if (!fast) {
    const Value rc = b().call((const void*)&h_kernel, mj::sig_of(&h_kernel),
                              {F_, ptr(ks.get())});
    code_.kernels.push_back(std::move(ks));
    after();
    if (k.scratch_len > 0 && op.sub == (uint16_t)KernelCall::ForwardSaveScratch)
      tape_credit_.f64 = 0;
    check_rc(rc);
    return true;
  }
  k.ctx = op_ctx(oi);
  k.variant = site.variant;
  fill_->need = std::max<int64_t>(
      fill_->need, (int64_t)m_.sites.size() + (int64_t)kernel_ops_total());
  bool listed = false;
  for (const KernelSlot* p : fill_->ops) listed |= p->ctx == k.ctx;
  if (!listed) fill_->ops.push_back(ks.get());
  const Value ctxs = load_ptr(F_, fo::ctxs, kFramePtrTag);
  const Value ctx = b().add(ctxs, ci((int64_t)(k.ctx * sizeof(KernelCtx))));
  // Emit OP_MATVEC and 1-column OP_GEMM inline using the exact same
  // veclift::blas::emit_small_gemv_* IR that the interpreter runs through
  // jit_blas::small_gemv_*. Disabled when target width/FMA differs (e.g.
  // STANLI_CPP_JIT_TARGET override) or jit_blas is inactive so both engines
  // always execute identical arithmetic.
  const auto inline_small_gemv = [&]() -> bool {
#if defined(STANLI_HAS_JIT_BLAS) && !defined(__EMSCRIPTEN__) &&          \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
     defined(_M_X64))
    if (site.udata || site.scratch_len != 0 || site.variant != 0 || k.n != 2)
      return false;
    const bool gemm = site.opcode == OP_GEMM;
    if (site.idata.size() != (gemm ? 3u : 2u) || (gemm && site.idata[2] != 1))
      return false;
    const int64_t rows = site.idata[0], cols = site.idata[1];
    if (rows < 1 || rows > 128 || cols < 1 || cols >= 128 ||
        k.in_len[0] != rows * cols || k.in_len[1] != cols)
      return false;
    if (!gemm && dense_blas::use_gemv(rows, cols)) return false;
    const jit_blas::Info bi = jit_blas::info();
    if (!bi.available || bi.lanes != b().lanes() ||
        bi.has_fma != target_.has_fma)
      return false;
    const auto overlap = [](int64_t a, int64_t na, int64_t c, int64_t nc) {
      return a < c + nc && c < a + na;
    };
    if (!backward) {
      if (k.out_len != rows) return false;
      for (int q = 0; q < 2; ++q)
        if (!k.in_src[q] && overlap(k.out_off, rows, k.in_off[q], k.in_len[q]))
          return false;
    } else {
      if (k.out_adj < 0 || k.out_adj_len != rows) return false;
      const int64_t a0 = gemm ? k.in_adj[0] : -1;
      const int64_t a1 = k.in_adj[1];
      if (a0 >= 0 && overlap(a0, rows * cols, k.out_adj, rows)) return false;
      if (a1 >= 0 && overlap(a1, cols, k.out_adj, rows)) return false;
      if (a0 >= 0 && a1 >= 0 && overlap(a0, rows * cols, a1, cols))
        return false;
    }
    const auto in_arr = [&](int q) -> std::pair<Value, mj::MemTag> {
      if (k.in_src[q])
        return {
            load_ptr(ctx, (int32_t)(offsetof(KernelCtx, in) + q * sizeof(Desc)),
                     kCtxTag),
            mj::MemTag{}};
      return {b().add(V_, ci(k.in_off[q] * 8)), vrun(k.in_off[q], k.in_len[q])};
    };
    const auto adj_arr = [&](int64_t at,
                             int64_t n) -> std::pair<Value, mj::MemTag> {
      return {b().add(A_, ci(at * 8)), arun(at, n)};
    };
    const auto [x_ptr, x_tag] = in_arr(0);
    const auto [b_ptr, b_tag] = in_arr(1);
    if (!backward) {
      veclift::blas::emit_small_gemv_fwd(
          b(), target_.has_fma, x_ptr, x_tag, b_ptr, b_tag,
          b().add(V_, ci(k.out_off * 8)), vrun(k.out_off, rows), rows, cols);
      return true;
    }
    const auto [d_ptr, d_tag] = adj_arr(k.out_adj, rows);
    if (gemm && k.in_adj[0] >= 0) {
      const auto [da_ptr, da_tag] = adj_arr(k.in_adj[0], rows * cols);
      veclift::blas::emit_small_gemv_outer(b(), target_.has_fma, d_ptr, d_tag,
                                           b_ptr, b_tag, da_ptr, da_tag, rows,
                                           cols);
    }
    if (k.in_adj[1] >= 0) {
      const auto [db_ptr, db_tag] = adj_arr(k.in_adj[1], cols);
      veclift::blas::emit_small_gemv_bwd(b(), target_.has_fma, x_ptr, x_tag,
                                         d_ptr, d_tag, db_ptr, db_tag, rows,
                                         cols);
    }
    return true;
#else
    return false;
#endif
  };
  if ((site.opcode == OP_MATVEC || site.opcode == OP_GEMM) &&
      inline_small_gemv()) {
    code_.kernels.push_back(std::move(ks));
    if (!backward) forget_value(out(op, 0));
    return true;
  }
  if (backward) {
    const auto store_out_adj = [&](int64_t slot, int32_t field) {
      b().store(
          b().load(Type::F64, A_, (int32_t)(slot * 8), atag(slot, slot + 1)),
          ctx, field, kCtxTag);
    };
    if (k.out_adj >= 0 && k.out_adj_len > 0)
      store_out_adj(k.out_adj, (int32_t)offsetof(KernelCtx, out_adj));
    if (k.out2_adj >= 0)
      store_out_adj(k.out2_adj, (int32_t)offsetof(KernelCtx, out2_adj));
  }
  const int32_t scratch_at = (int32_t)offsetof(KernelCtx, scratch);
  const int64_t len = k.scratch_len;
  Value start, s0, scratch_ptr;
  if (len > 0 && !backward) {
    // kernel_call's forward: the scratch starts at the first multiple of
    // kScratchAlignment at or above the tape top, with room for the pad.
    start = getk(kKeyTapeTop);
    const Value pad =
        b().band(b().sub(ci(0), start), ci(kScratchAlignment - 1));
    s0 = b().add(start, pad);
    const Value need = b().add(s0, ci(len + 1));
    const int64_t worst = len + kScratchAlignment;
    if (tape_credit_.f64 >= worst) {
      tape_credit_.f64 -= worst;
    } else {
      tape_credit_.f64 = 0;
      const Value cap = b().load(Type::I64, F_, fo::tape_f64_cap, kFrameTag);
      const mj::Block grow = block({}, true), cont = block();
      b().br_cond(b().cmp(Cond::Gt, need, cap), grow, {}, cont, {});
      std::vector<Arm> arms;
      arms.push_back(Arm{cont, env_});
      b().set_block(grow);
      {
        const Value rc =
            call_helper((const void*)&h_tape_grow, mj::sig_of(&h_tape_grow),
                        {F_, ci32(0), need});
        check_rc(rc);
        arms.push_back(Arm{b().current(), env_});
      }
      join(std::move(arms));
    }
    scratch_ptr = b().add(getk(kKeyTapeBase), b().shl(s0, ci(3)));
    store_ptr(scratch_ptr, ctx, scratch_at, kCtxTag);
  }
  const auto inline_small_linalg = [&]() -> bool {
#if defined(STANLI_HAS_JIT_BLAS) && !defined(__EMSCRIPTEN__) &&          \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
     defined(_M_X64))
    const jit_blas::Info bi = jit_blas::info();
    if (!bi.available || bi.lanes != b().lanes() ||
        bi.has_fma != target_.has_fma)
      return false;
    const auto in_arr = [&](int q) -> std::pair<Value, mj::MemTag> {
      if (k.in_src[q])
        return {
            load_ptr(ctx, (int32_t)(offsetof(KernelCtx, in) + q * sizeof(Desc)),
                     kCtxTag),
            mj::MemTag{}};
      return {b().add(V_, ci(k.in_off[q] * 8)), vrun(k.in_off[q], k.in_len[q])};
    };
    const auto adj_arr = [&](int64_t at,
                             int64_t n) -> std::pair<Value, mj::MemTag> {
      return {b().add(A_, ci(at * 8)), arun(at, n)};
    };
    const KernelFn fb_fn = backward ? site.backward : site.forward;
    if (!fb_fn) return false;
    const bool fb_nothrow = calls_directly(site);
    const auto with_fallback = [&](Value bad, auto&& ok_body) {
      const mj::Block fb = block({}, true), ok = block();
      b().br_cond(bad, fb, {}, ok, {});
      const Env before = env_;
      b().set_block(fb);
      Value rc;
      if (fb_nothrow)
        b().call((const void*)fb_fn, Sig{Type::Void, {Type::I64}, 0b1}, {ctx});
      else
        rc = b().call((const void*)&stanli_ir_call, mj::sig_of(&stanli_ir_call),
                      {ctx, ptr((const void*)fb_fn), F_});
      after();
      if (!fb_nothrow) check_rc(rc);
      std::vector<Arm> arms{Arm{b().current(), env_}};
      env_ = before;
      b().set_block(ok);
      ok_body();
      arms.push_back(Arm{b().current(), env_});
      join(std::move(arms));
    };
    const auto vr = [&](int64_t off, int64_t len) { return vrun(off, len); };
    const auto ar = [&](int64_t off, int64_t len) { return arun(off, len); };
    if (site.opcode == OP_CHOLESKY)
      return small_linalg_emit::emit_cholesky(b(), site, k, backward, V_, A_,
                                              vr, ar, in_arr, adj_arr,
                                              with_fallback);
    if (site.opcode == OP_MDIVIDE_LEFT_TRI_LOW ||
        site.opcode == OP_MDIVIDE_RIGHT_TRI_LOW ||
        site.opcode == OP_MDIVIDE_LEFT_SPD ||
        site.opcode == OP_MDIVIDE_RIGHT_SPD)
      return small_linalg_emit::emit_small_solve(
          b(), site, k, backward, V_, vr, in_arr, adj_arr, with_fallback);
    if (!backward && site.opcode == OP_MULTI_NORMAL_CHOL_LPDF &&
        (len == 0 || op.sub == (uint16_t)KernelCall::ForwardSaveScratch))
      return small_linalg_emit::emit_mnc_fwd(
          b(), site, k, V_, vr, len > 0 ? scratch_ptr : b().ci64(0),
          len > 0 ? kTapeTag : mj::MemTag{}, len > 0, in_arr, with_fallback);
#endif
    return false;
  };
  if (inline_small_linalg()) {
    code_.kernels.push_back(std::move(ks));
    if (!backward) forget_value(out(op, 0));
    if (len > 0 && op.sub == (uint16_t)KernelCall::ForwardSaveScratch) {
      forget_frame();
      const Value top = b().add(s0, ci(len));
      b().store_idx(b().i64_to_f64(b().sub(s0, start)), getk(kKeyTapeBase), top,
                    3, kTapeTag);
      putk(kKeyTapeTop, b().add(top, ci(1)));
    }
    return true;
  }
  const KernelFn fn = backward ? site.backward : site.forward;
  const bool nothrow = fn != nullptr && calls_directly(site);
  const KernelSlot* slot = ks.get();
  code_.kernels.push_back(std::move(ks));
  const auto emit_site_call = [&] {
    Value rc;
    if (nothrow)
      b().call((const void*)fn, Sig{Type::Void, {Type::I64}, 0b1}, {ctx});
    else
      rc = b().call((const void*)&stanli_ir_call, mj::sig_of(&stanli_ir_call),
                    {ctx, ptr((const void*)fn), F_});
    after();
    if (!nothrow) check_rc(rc);
  };
  if (len > 0 && backward) {
    // kernel_call's pop: the scratch block sits below the tape top, with
    // its alignment pad as a double on top. Too short a tape takes
    // h_kernel, which raises the interpreter's error.
    const int64_t key = kKeyTapeTop;
    const Value pos = getk(key);
    const mj::Block slow = block({}, true), cont = block();
    b().br_cond(b().cmp(Cond::Lt, pos, ci(len + 1)), slow, {}, cont, {});
    const Env before = env_;
    b().set_block(slow);
    const Value src = b().call((const void*)&h_kernel, mj::sig_of(&h_kernel),
                               {F_, ptr((const void*)slot)});
    forget_frame();
    check_rc(src);
    std::vector<Arm> arms;
    arms.push_back(Arm{b().current(), env_});
    env_ = before;
    b().set_block(cont);
    const Value end = b().add(getk(kKeyTapeBase), b().shl(pos, ci(3)));
    const Value pad = b().f64_to_i64(b().load(Type::F64, end, -8, kTapeTag));
    store_ptr(b().add(end, ci(-8 * (len + 1))), ctx, scratch_at, kCtxTag);
    putk(key, b().sub(b().sub(pos, ci(len + 1)), pad));
    emit_site_call();
    arms.push_back(Arm{b().current(), env_});
    join(std::move(arms));
    return true;
  }
  emit_site_call();
  if (len > 0 && op.sub == (uint16_t)KernelCall::ForwardSaveScratch) {
    // The pad goes on top of the scratch, and the top moves past both.
    forget_frame();
    const Value top = b().add(s0, ci(len));
    b().store_idx(b().i64_to_f64(b().sub(s0, start)), getk(kKeyTapeBase), top,
                  3, kTapeTag);
    putk(kKeyTapeTop, b().add(top, ci(1)));
  }
  return true;
}

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_CPPJIT_FRONTEND
