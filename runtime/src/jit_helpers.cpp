// The C-ABI helpers that code from the C++ JIT calls (see jit_cpp.hpp).
// Kept apart from jit_lower.cpp because they include Stan Math through
// stanlir_semantics.hpp. None of them throws: an exception is stored in the
// frame and the helper returns 1.
#include "jit_microjit.hpp"
// A build without the JIT (jit_microjit.hpp: STANLI_CPPJIT_FRONTEND) compiles
// this file to nothing.
#ifdef STANLI_CPPJIT_FRONTEND

#include "stanlir_block_prog.hpp"
#include "stanlir_vm_vec.hpp"

#include <stanli/kernel_call.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_semantics.hpp>

#include <cmath>
#include <cstring>
#include <algorithm>
#include <memory>
#include <stdexcept>

namespace stanli {
namespace ir {
namespace cppjit {

namespace {
int32_t store_exception(IrFrame* f) noexcept {
  f->exception = std::current_exception();
  return 1;
}
}  // namespace

// The interpreter's own vector rule loops (stanlir_vm_vec.hpp), so the adds
// happen in the same order.
namespace {
uint32_t off32(int64_t o) { return o < 0 ? kNone : (uint32_t)o; }
}  // namespace

int32_t h_adj_unary_v(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    const vmvec::VmUnaryVRule v{
        off32(r->ca),     off32(r->va), off32(r->vy), off32(r->vseed),
        (uint32_t)r->len, r->op_aux,    r->ow};
    vmvec::vm_adj_unary_v(v, f->vals, f->adj);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_adj_bin_v(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    const vmvec::VmBinRule v{off32(r->ca),
                             off32(r->cb),
                             off32(r->va),
                             off32(r->vb),
                             off32(r->vy),
                             off32(r->vseed),
                             (uint32_t)r->len,
                             (uint8_t)r->op_aux,
                             r->law,
                             r->sa,
                             r->sb,
                             r->ow};
    vmvec::vm_adj_bin_gen(v, f->vals, f->adj);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

// vm_adj_unary_v and the default loops of vm_adj_bin_gen with the op fixed
// at compile time: the same pullback (the switches of unary_pullback and
// binary_pullback call these templates), without the per-element dispatch.
namespace {
template <UnaryOp OP>
int32_t h_adj_unary_of(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    double* const c = f->adj + r->ca;
    const double* const xv = f->vals + r->va;
    const double* const yv = f->vals + r->vy;
    const double* const sv = f->vals + r->vseed;
    const uint32_t uaux = r->op_aux >> 16;
    const uint32_t len = (uint32_t)r->len;
    if constexpr (OP == UnaryOp::Log1pExp) {
      // The pullback is seed * inv_logit(x). block_inv_logit computes each
      // lane with the same inv_logit_lane (and Stan Math's inv_logit past
      // |x| > 700) that the scalar rule uses, so the bits match the VM.
      double g[64];
      for (uint32_t n0 = 0; n0 < len; n0 += 64) {
        const uint32_t k = len - n0 < 64 ? len - n0 : 64;
        block_math::block_inv_logit(xv + n0, g, (int)k);
        if (r->ow) {
          for (uint32_t i = 0; i < k; ++i) {
            double acc = 0.0;
            acc += sv[n0 + i] * g[i];
            c[n0 + i] = acc;
          }
        } else {
          for (uint32_t i = 0; i < k; ++i) c[n0 + i] += sv[n0 + i] * g[i];
        }
      }
      return 0;
    }
    if (r->ow) {
      for (uint32_t n = 0; n < len; ++n) {
        double acc = 0.0;
        unary_pullback_of<OP>(uaux, xv[n], yv[n], sv[n], acc);
        c[n] = acc;
      }
    } else {
      for (uint32_t n = 0; n < len; ++n)
        unary_pullback_of<OP>(uaux, xv[n], yv[n], sv[n], c[n]);
    }
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

template <BinaryOp OP>
int32_t h_adj_bin_of(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    double* const ca = r->ca >= 0 ? f->adj + r->ca : nullptr;
    double* const cb = r->cb >= 0 ? f->adj + r->cb : nullptr;
    const double* const av = f->vals + r->va;
    const double* const bv = f->vals + r->vb;
    const double* const yv = f->vals + r->vy;
    const double* const sv = f->vals + r->vseed;
    const uint32_t len = (uint32_t)r->len, sa = r->sa, sb = r->sb;
    if (r->ow) {
      for (uint32_t n = 0; n < len; ++n) {
        const uint32_t ia = n * sa, ib = n * sb;
        double ra = 0.0, rb = 0.0;
        binary_pullback_of<OP>(r->law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
        if (ca) ca[ia] = ra;
        if (cb) cb[ib] = rb;
      }
    } else {
      double sink_a = 0.0, sink_b = 0.0;
      for (uint32_t n = 0; n < len; ++n) {
        const uint32_t ia = n * sa, ib = n * sb;
        double& ra = ca ? ca[ia] : sink_a;
        double& rb = cb ? cb[ib] : sink_b;
        binary_pullback_of<OP>(r->law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
      }
    }
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}
}  // namespace

const void* adj_unary_v_fn(uint32_t op_aux) {
#define STANLI_U(X) \
  case UnaryOp::X:  \
    return (const void*)&h_adj_unary_of<UnaryOp::X>
  switch ((UnaryOp)(op_aux & 0xFFFFu)) {
    STANLI_U(Neg);
    STANLI_U(Exp);
    STANLI_U(Log);
    STANLI_U(Log1p);
    STANLI_U(Expm1);
    STANLI_U(Sin);
    STANLI_U(Cos);
    STANLI_U(Tan);
    STANLI_U(Sqrt);
    STANLI_U(Square);
    STANLI_U(Fabs);
    STANLI_U(Tanh);
    STANLI_U(Sinh);
    STANLI_U(Cosh);
    STANLI_U(Atan);
    STANLI_U(Asin);
    STANLI_U(Acos);
    STANLI_U(Lgamma);
    STANLI_U(Erf);
    STANLI_U(Erfc);
    STANLI_U(Inv);
    STANLI_U(Log1m);
    STANLI_U(Table);
    STANLI_U(InvLogit);
    STANLI_U(Logit);
    STANLI_U(Digamma);
    STANLI_U(Log1pExp);
    default:
      return (const void*)&h_adj_unary_v;
  }
#undef STANLI_U
}

const void* adj_bin_v_fn(uint32_t op) {
#define STANLI_B(X) \
  case BinaryOp::X: \
    return (const void*)&h_adj_bin_of<BinaryOp::X>
  switch ((BinaryOp)op) {
    STANLI_B(Div);
    STANLI_B(Pow);
    STANLI_B(Fmax);
    STANLI_B(Fmin);
    STANLI_B(Atan2);
    STANLI_B(Hypot);
    STANLI_B(LogSumExp);
    STANLI_B(LogDiffExp);
    STANLI_B(MultiplyLog);
    STANLI_B(Lbeta);
    // Add, Sub and Mul have their own loops in vm_adj_bin_gen
    default:
      return (const void*)&h_adj_bin_v;
  }
#undef STANLI_B
}

void h_adj_fma_v(IrFrame* f, const AdjRuleSlot* r) noexcept {
  const vmvec::VmFmaRule v{off32(r->ca),
                           off32(r->cb),
                           off32(r->cc),
                           off32(r->va),
                           off32(r->vb),
                           off32(r->vseed),
                           (uint32_t)r->len,
                           r->sa,
                           r->sb,
                           r->sc,
                           (uint8_t)((r->ow ? 1u : 0u) | (r->neg_p ? 2u : 0u) |
                                     (r->neg_c ? 4u : 0u))};
  vmvec::vm_adj_fma_rule(v, f->vals, f->adj);
}

void h_adj_fma_fold(IrFrame* f, const AdjRuleSlot* r) noexcept {
  const vmvec::VmFmaFoldRule v{
      off32(r->ca),    off32(r->ea),
      off32(r->cb),    off32(r->eb),
      off32(r->cc),    off32(r->ec),
      off32(r->va),    off32(r->vb),
      off32(r->vseed), (uint32_t)r->len,
      r->sa,           r->sb,
      r->sc,           (uint8_t)((r->neg_p ? 1u : 0u) | (r->neg_c ? 2u : 0u))};
  vmvec::vm_adj_fma_fold(v, f->vals, f->adj);
}

int32_t h_log_mix_v(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    const double* const v = f->vals;
    double* const y = f->vals + r->vy;
    for (int64_t n = 0; n < r->len; ++n)
      y[n] = special_value(STANLI_JIT_SPECIAL_LOG_MIX, v[r->va + n * r->sa],
                           v[r->vb + n * r->sb], v[r->vc + n * r->sc]);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_log_mix_pb(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    const double* const v = f->vals;
    double* const ca = r->ca >= 0 ? f->adj + r->ca : nullptr;
    double* const cb = r->cb >= 0 ? f->adj + r->cb : nullptr;
    double* const cc = r->cc >= 0 ? f->adj + r->cc : nullptr;
    const bool ow = r->ow != 0;
    for (int64_t n = 0; n < r->len; ++n) {
      const int64_t ia = n * r->sa, ib = n * r->sb, ic = n * r->sc;
      const double z = ow ? 0.0 : -0.0;
      double d[3] = {z, z, z};
      special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, v[r->va + ia], v[r->vb + ib],
                       v[r->vc + ic], v[r->vy + n], v[r->vseed + n], d);
      if (ow) {
        if (ca) ca[ia] = d[0];
        if (cb) cb[ib] = d[1];
        if (cc) cc[ic] = d[2];
      } else {
        if (ca) ca[ia] += d[0];
        if (cb) cb[ib] += d[1];
        if (cc) cc[ic] += d[2];
      }
    }
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_velem(IrFrame* f, const VElemSlot* s) noexcept {
  try {
    double* const v = f->vals;
    double* const y = v + s->y;
    const double *a = v + s->a, *b = v + s->b, *c = v + s->c;
    const uint32_t len = s->len;
    if (s->kind == 0) {
      if (s->alias)
        vmvec::vm_vunary_alias(y, a, len, (UnaryOp)s->op, s->aux);
      else
        vmvec::vm_vunary_disjoint(y, a, len, (UnaryOp)s->op, s->aux);
      return 0;
    }
    if (s->kind == 2) {
      if (s->alias)
        vmvec::vm_vfma_alias(y, a, b, c, len, (uint8_t)s->aux, s->strides);
      else
        vmvec::vm_vfma_disjoint(y, a, b, c, len, (uint8_t)s->aux, s->strides);
      return 0;
    }
    const uint8_t st = (uint8_t)s->strides;
    switch ((BinaryOp)s->op) {
      case BinaryOp::Add:
        if (s->alias)
          vmvec::vm_vadd_alias(y, a, b, len, st);
        else
          vmvec::vm_vadd_disjoint(y, a, b, len, st);
        return 0;
      case BinaryOp::Sub:
        if (s->alias)
          vmvec::vm_vsub_alias(y, a, b, len, st);
        else
          vmvec::vm_vsub_disjoint(y, a, b, len, st);
        return 0;
      case BinaryOp::Mul:
        if (s->alias)
          vmvec::vm_vmul_alias(y, a, b, len, st);
        else
          vmvec::vm_vmul_disjoint(y, a, b, len, st);
        return 0;
      case BinaryOp::Div:
        if (s->alias)
          vmvec::vm_vdiv_alias(y, a, b, len, st);
        else
          vmvec::vm_vdiv_disjoint(y, a, b, len, st);
        return 0;
      default: {  // VBinGen
        const uint32_t sa = (st >> 1) & 1u, sb = st & 1u;
        const BinaryOp bop = (BinaryOp)s->op;
        for (uint32_t n = 0; n < len; ++n)
          y[n] = binary_value(bop, a[n * sa], b[n * sb]);
        return 0;
      }
    }
  } catch (...) {
    return store_exception(f);
  }
}

uint64_t FallbackSlot::next_uid() noexcept {
  static std::atomic<uint64_t> n{0};
  return n.fetch_add(1, std::memory_order_relaxed);
}

// The op as interpret_op runs it, compiled once per frame and kept in the
// frame's FrameOpCache: the compiled op addresses the frame's memory and
// has scratch of its own, so frames (and threads) never share one. A frame
// is run by one thread at a time, so the cache needs no lock.
int32_t h_fallback(IrFrame* f, const FallbackSlot* s) noexcept {
  if (s->count) s->calls.fetch_add(1, std::memory_order_relaxed);
  auto* cache = static_cast<FrameOpCache*>(f->op_cache);
  if (!cache) return interpret_op(*s->m, s->fn, *f, OpId{s->op});
  void* p = nullptr;
  auto it = cache->ops.find(s->uid);
  if (it != cache->ops.end()) {
    p = it->second;
  } else {
    p = interpret_op_prepare(*s->m, s->fn, *f, OpId{s->op}, s->sk);
    if (p) {
      try {
        cache->ops.emplace(s->uid, p);
      } catch (...) {  // out of memory: release the op and interpret
        interpret_op_release(p);
        p = nullptr;
      }
    }
  }
  if (!p) return interpret_op(*s->m, s->fn, *f, OpId{s->op});
  return interpret_op_cached(p, *s->m, s->fn, *f, OpId{s->op});
}

int32_t h_unary(IrFrame* f, uint32_t op, uint32_t aux, double x,
                double* out) noexcept {
  try {
    *out = unary_value((UnaryOp)op, aux, x);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_binary(IrFrame* f, uint32_t op, double a, double b,
                 double* out) noexcept {
  try {
    *out = binary_value((BinaryOp)op, a, b);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

// AdjUnaryGenS of the VM.
int32_t h_unary_pb(IrFrame* f, uint32_t aux, uint32_t ow, double x, double y,
                   double t, double* cell) noexcept {
  try {
    double acc = ow ? 0.0 : *cell;
    unary_pullback((UnaryOp)(aux & 0xFFFFu), aux >> 16, x, y, t, acc);
    *cell = acc;
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

// vm_adj_bin_gen for one element.
int32_t h_binary_pb(IrFrame* f, const BinRule* r) noexcept {
  try {
    const double* vals = f->vals;
    double* adj = f->adj;
    double* ca = r->ca >= 0 ? adj + r->ca : nullptr;
    double* cb = r->cb >= 0 ? adj + r->cb : nullptr;
    const double a = vals[r->va], b = vals[r->vb], y = vals[r->vy],
                 s = vals[r->vs];
    if (r->ow) {
      double ra = 0.0, rb = 0.0;
      binary_pullback((BinaryOp)r->bop, r->law, a, b, y, s, ra, rb);
      if (ca) *ca = ra;
      if (cb) *cb = rb;
    } else {
      double sink_a = 0.0, sink_b = 0.0;
      double& ra = ca ? *ca : sink_a;
      double& rb = cb ? *cb : sink_b;
      binary_pullback((BinaryOp)r->bop, r->law, a, b, y, s, ra, rb);
    }
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

// h_unary_pb and h_binary_pb with the op fixed at compile time.
namespace {
template <UnaryOp OP>
int32_t h_unary_pb_of(IrFrame* f, uint32_t aux, uint32_t ow, double x, double y,
                      double t, double* cell) noexcept {
  try {
    double acc = ow ? 0.0 : *cell;
    unary_pullback_of<OP>(aux >> 16, x, y, t, acc);
    *cell = acc;
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}
template <BinaryOp OP>
int32_t h_binary_pb_of(IrFrame* f, const BinRule* r) noexcept {
  try {
    const double* vals = f->vals;
    double* adj = f->adj;
    double* ca = r->ca >= 0 ? adj + r->ca : nullptr;
    double* cb = r->cb >= 0 ? adj + r->cb : nullptr;
    const double a = vals[r->va], b = vals[r->vb], y = vals[r->vy],
                 s = vals[r->vs];
    if (r->ow) {
      double ra = 0.0, rb = 0.0;
      binary_pullback_of<OP>(r->law, a, b, y, s, ra, rb);
      if (ca) *ca = ra;
      if (cb) *cb = rb;
    } else {
      double sink_a = 0.0, sink_b = 0.0;
      double& ra = ca ? *ca : sink_a;
      double& rb = cb ? *cb : sink_b;
      binary_pullback_of<OP>(r->law, a, b, y, s, ra, rb);
    }
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}
}  // namespace

const void* unary_pb_fn(uint32_t aux) {
#define STANLI_U(X) \
  case UnaryOp::X:  \
    return (const void*)&h_unary_pb_of<UnaryOp::X>
  switch ((UnaryOp)(aux & 0xFFFFu)) {
    STANLI_U(Neg);
    STANLI_U(Exp);
    STANLI_U(Log);
    STANLI_U(Log1p);
    STANLI_U(Expm1);
    STANLI_U(Sin);
    STANLI_U(Cos);
    STANLI_U(Tan);
    STANLI_U(Sqrt);
    STANLI_U(Square);
    STANLI_U(Fabs);
    STANLI_U(Tanh);
    STANLI_U(Sinh);
    STANLI_U(Cosh);
    STANLI_U(Atan);
    STANLI_U(Asin);
    STANLI_U(Acos);
    STANLI_U(Lgamma);
    STANLI_U(Erf);
    STANLI_U(Erfc);
    STANLI_U(Inv);
    STANLI_U(Log1m);
    STANLI_U(Table);
    STANLI_U(InvLogit);
    STANLI_U(Logit);
    STANLI_U(Digamma);
    STANLI_U(Log1pExp);
    default:
      return (const void*)&h_unary_pb;
  }
#undef STANLI_U
}

const void* binary_pb_fn(uint32_t op) {
#define STANLI_B(X) \
  case BinaryOp::X: \
    return (const void*)&h_binary_pb_of<BinaryOp::X>
  switch ((BinaryOp)op) {
    STANLI_B(Add);
    STANLI_B(Sub);
    STANLI_B(Mul);
    STANLI_B(Div);
    STANLI_B(Pow);
    STANLI_B(Fmax);
    STANLI_B(Fmin);
    STANLI_B(Atan2);
    STANLI_B(Hypot);
    STANLI_B(LogSumExp);
    STANLI_B(LogDiffExp);
    STANLI_B(MultiplyLog);
    STANLI_B(Lbeta);
    default:
      return (const void*)&h_binary_pb;
  }
#undef STANLI_B
}

// InterpRunner's kptr: a prefilled operand of two or more elements is read
// in place from the pool or the data.
inline double* kin(IrFrame* f, const KernelSlot* s, int k) {
  if (s->in_src[k]) {
    const Module& m = *static_cast<const Module*>(f->module);
    const double* pool =
        f->pool ? f->pool : (m.pool.empty() ? nullptr : m.pool.data());
    const double* base = s->in_src[k] == 1 ? pool : f->data;
    if (base) return const_cast<double*>(base + s->in_aux[k]);
  }
  return f->vals + s->in_off[k];
}

namespace {
int32_t kernel_call(IrFrame* f, const KernelSlot* s) noexcept;

// The interpreter's exec_kernel_fold: each listed cell takes the call's
// terms in a buffer of -0.0 and folds them in afterwards.
int32_t kernel_fold(IrFrame* f, const KernelSlot* s) noexcept {
  const Module& m = *static_cast<const Module*>(f->module);
  const KernelSite& site = m.sites[s->site];
  double* adj = f->adj;
  if (s->fold_direct) {
    KernelCtx& ctx = f->ctxs[s->site];
    double* vals = f->vals;
    ctx.variant = site.variant;
    ctx.idata = site.idata.empty() ? nullptr : site.idata.data();
    ctx.n_idata = (int64_t)site.idata.size();
    ctx.udata = site.udata.get();
    ctx.eval_state = f->eval_state;
    ctx.unit_seed = s->unit_seed;
    ctx.state = nullptr;
    ctx.dyn_lengths = 0;
    ctx.dyn_extent_in = -1;
    ctx.dyn_capacity = 0;
    for (int k = 0; k < s->n; ++k) {
      ctx.in[k] = Desc{kin(f, s, k), s->in_len[k]};
      ctx.in_adj[k] =
          Desc{s->in_adj[k] >= 0 ? adj + s->in_adj[k] : nullptr, s->in_len[k]};
    }
    ctx.n_in = s->n;
    ctx.out = Desc{vals + s->out_off, s->out_len};
    if (s->out_adj >= 0) {
      ctx.out_adj_vec = Desc{adj + s->out_adj, s->out_adj_len};
      ctx.out_adj = s->out_adj_len > 0 ? adj[s->out_adj] : 0.0;
    } else {
      ctx.out_adj_vec = Desc{nullptr, s->out_adj_len};
      ctx.out_adj = 0.0;
    }
    ctx.out2 = Desc{nullptr, 0};
    ctx.out2_adj = 0.0;
    ctx.scratch = adj + s->fold_comp[0];
    site.backward(ctx);
    ctx.scratch = nullptr;
    return 0;
  }
  int64_t total = 0;
  for (int j = 0; j < s->n_fold; ++j) total += s->fold_len[j];
  // A local buffer, as exec_kernel_fold has: the kernel may call back into
  // h_kernel (an ODE or map_rect body), which needs its own.
  double small[64];
  std::unique_ptr<double[]> big;
  double* keep = small;
  if (total > 64) {
    try {
      big.reset(new double[(size_t)total]);
    } catch (...) {
      return store_exception(f);
    }
    keep = big.get();
  }
  for (int j = 0, at = 0; j < s->n_fold; at += (int)s->fold_len[j], ++j) {
    double* cell = adj + s->fold_cell[j];
    std::copy_n(cell, s->fold_len[j], keep + at);
    std::fill_n(cell, s->fold_len[j], -0.0);
  }
  const int32_t rc = kernel_call(f, s);
  for (int64_t j = 0, at = 0; j < s->n_fold; at += s->fold_len[j], ++j) {
    double* cell = adj + s->fold_cell[j];
    double* comp = adj + s->fold_comp[j];
    for (int64_t i = 0; i < s->fold_len[j]; ++i) {
      const double term = cell[i];
      cell[i] = keep[at + i];
      if (rc == 0) fold_add(cell[i], term, comp[i]);
    }
  }
  return rc;
}
}  // namespace

int32_t h_kernel(IrFrame* f, const KernelSlot* s) noexcept {
  return s->n_fold > 0 ? kernel_fold(f, s) : kernel_call(f, s);
}

namespace {
int32_t kernel_call(IrFrame* f, const KernelSlot* s) noexcept {
  const Module& m = *static_cast<const Module*>(f->module);
  const KernelSite& site = m.sites[s->site];
  KernelCtx& ctx = f->ctxs[s->site];
  double* vals = f->vals;
  double* adj = f->adj;
  ctx.variant = site.variant;
  ctx.idata = site.idata.empty() ? nullptr : site.idata.data();
  ctx.n_idata = (int64_t)site.idata.size();
  ctx.udata = site.udata.get();
  ctx.eval_state = f->eval_state;
  ctx.unit_seed = s->unit_seed;
  ctx.state = f->states ? f->states[s->site] : nullptr;
  ctx.dyn_lengths = s->dyn_lengths;
  ctx.dyn_extent_in = s->dyn_lengths ? s->dyn_extent_in : (int8_t)-1;
  ctx.dyn_capacity = s->dyn_lengths ? s->dyn_capacity : 0;
  TapeArena& tape = f->tape;
  const KernelCall call = (KernelCall)s->call;
  if (call == KernelCall::Forward || call == KernelCall::ForwardSaveScratch) {
    for (int k = 0; k < s->n; ++k) ctx.in[k] = Desc{kin(f, s, k), s->in_len[k]};
    ctx.n_in = s->n;
    ctx.out = Desc{vals + s->out_off, s->out_len};
    ctx.out2 = s->out2_off >= 0 ? Desc{vals + s->out2_off, s->out2_len}
                                : Desc{nullptr, 0};
    ctx.out_adj = 0.0;
    ctx.out_adj_vec = Desc{nullptr, 0};
    ctx.out2_adj = 0.0;
    if (s->dyn_lengths) {
      try {
        apply_dynamic_length(ctx, true);
      } catch (...) {
        return store_exception(f);
      }
      std::fill(ctx.out.data + ctx.out.len, ctx.out.data + s->out_len, 0.0);
    }
    const int64_t len = s->scratch_len;
    const int64_t saved_top = tape.f64_top;
    int64_t pad = 0;
    if (len > 0) {
      const int64_t start = tape.f64_top;
      pad = (kScratchAlignment - start % kScratchAlignment) % kScratchAlignment;
      try {
        tape.reserve_f64(start + pad + len + 1);
      } catch (...) {
        return store_exception(f);
      }
      ctx.scratch = tape.f64 + start + pad;
    } else {
      ctx.scratch = nullptr;
    }
    const int32_t status = stanli_ir_call(&ctx, site.forward, f);
    if (status != 0) return status;
    if (len > 0) {
      if (call == KernelCall::ForwardSaveScratch) {
        tape.f64[saved_top + pad + len] = (double)pad;
        tape.f64_top = saved_top + pad + len + 1;
      } else {
        tape.f64_top = saved_top;
      }
    }
    return 0;
  }
  for (int k = 0; k < s->n; ++k) {
    ctx.in[k] = Desc{kin(f, s, k), s->in_len[k]};
    ctx.in_adj[k] =
        Desc{s->in_adj[k] >= 0 ? adj + s->in_adj[k] : nullptr, s->in_len[k]};
  }
  ctx.n_in = s->n;
  ctx.out = Desc{vals + s->out_off, s->out_len};
  if (s->out_adj >= 0) {
    ctx.out_adj_vec = Desc{adj + s->out_adj, s->out_adj_len};
    ctx.out_adj = s->out_adj_len > 0 ? adj[s->out_adj] : 0.0;
  } else {
    ctx.out_adj_vec = Desc{nullptr, s->out_adj_len};
    ctx.out_adj = 0.0;
  }
  if (s->out2_off >= 0) {
    ctx.out2 = Desc{vals + s->out2_off, s->out2_len};
    ctx.out2_adj = s->out2_adj >= 0 ? adj[s->out2_adj] : 0.0;
  } else {
    ctx.out2 = Desc{nullptr, 0};
    ctx.out2_adj = 0.0;
  }
  if (s->dyn_lengths) {
    try {
      apply_dynamic_length(ctx, false);
    } catch (...) {
      return store_exception(f);
    }
  }
  const int64_t len = s->scratch_len;
  if (len > 0) {
    int64_t& pos =
        call == KernelCall::BackwardRead ? tape.f64_cursor : tape.f64_top;
    if (pos < len + 1) {
      try {
        throw std::logic_error("StanLIR: scratch underflow");
      } catch (...) {
        return store_exception(f);
      }
    }
    const int64_t pad = (int64_t)tape.f64[pos - 1];
    ctx.scratch = tape.f64 + (pos - 1 - len);
    pos -= len + 1 + pad;
  } else {
    ctx.scratch = nullptr;
  }
  return stanli_ir_call(&ctx, site.backward, f);
}
}  // namespace

// A fast-path call (lower_kernel) at a site with run-time lengths and no
// scratch: the op's own context, which h_fill_ctxs filled, with the views
// that the last call narrowed set back to their full length, then narrowed
// to this call's extent as kernel_call does.
int32_t h_kernel_dyn(IrFrame* f, const KernelSlot* s, const void* fn) noexcept {
  KernelCtx& ctx = f->ctxs[s->ctx];
  const bool backward = s->call >= (uint8_t)KernelCall::BackwardPop;
  double* adj = f->adj;
  for (int k = 0; k < s->n; ++k) {
    ctx.in[k] = Desc{kin(f, s, k), s->in_len[k]};
    ctx.in_adj[k] = backward
                        ? Desc{s->in_adj[k] >= 0 ? adj + s->in_adj[k] : nullptr,
                               s->in_len[k]}
                        : Desc{nullptr, 0};
  }
  ctx.n_in = s->n;
  ctx.out.len = s->out_len;
  ctx.out_adj_vec =
      backward
          ? Desc{s->out_adj >= 0 ? adj + s->out_adj : nullptr, s->out_adj_len}
          : Desc{nullptr, 0};
  ctx.dyn_lengths = s->dyn_lengths;
  ctx.dyn_extent_in = s->dyn_extent_in;
  ctx.dyn_capacity = s->dyn_capacity;
  try {
    apply_dynamic_length(ctx, !backward);
  } catch (...) {
    return store_exception(f);
  }
  if (!backward)
    std::fill(ctx.out.data + ctx.out.len, ctx.out.data + s->out_len, 0.0);
  return stanli_ir_call(&ctx, (KernelFn)fn, f);
}

// Stores the fields of each fast-path kernel call's own context that stay
// the same from call to call, as h_kernel stores them. The per-call code
// stores the output adjoints and the scratch.
int32_t h_fill_ctxs(IrFrame* f, const CtxFill* c) noexcept {
  if (f->n_ctxs < c->need) {
    try {
      throw std::logic_error(
          "StanLIR: the frame has fewer kernel contexts than the module");
    } catch (...) {
      return store_exception(f);
    }
  }
  const Module& m = *static_cast<const Module*>(f->module);
  double* vals = f->vals;
  double* adj = f->adj;
  for (const KernelSlot* s : c->ops) {
    const KernelSite& site = m.sites[s->site];
    KernelCtx& ctx = f->ctxs[s->ctx];
    ctx.variant = s->variant;
    ctx.idata = site.idata.empty() ? nullptr : site.idata.data();
    ctx.n_idata = (int64_t)site.idata.size();
    ctx.udata = site.udata.get();
    ctx.eval_state = f->eval_state;
    ctx.unit_seed = s->unit_seed;
    ctx.state = f->states ? f->states[s->site] : nullptr;
    // h_kernel_dyn sets these on each call too; a ranged call that
    // jit_microjit_ops.cpp makes inline reads them from here.
    ctx.dyn_lengths = s->dyn_lengths;
    ctx.dyn_extent_in = s->dyn_extent_in;
    ctx.dyn_capacity = s->dyn_capacity;
    ctx.scratch = nullptr;
    ctx.out_adj = 0.0;
    ctx.out2_adj = 0.0;
    const bool backward = s->call >= (uint8_t)KernelCall::BackwardPop;
    for (int k = 0; k < s->n; ++k) {
      ctx.in[k] = Desc{kin(f, s, k), s->in_len[k]};
      ctx.in_adj[k] =
          backward ? Desc{s->in_adj[k] >= 0 ? adj + s->in_adj[k] : nullptr,
                          s->in_len[k]}
                   : Desc{nullptr, 0};
    }
    ctx.n_in = s->n;
    ctx.out = Desc{vals + s->out_off, s->out_len};
    ctx.out2 = s->out2_off >= 0 ? Desc{vals + s->out2_off, s->out2_len}
                                : Desc{nullptr, 0};
    if (!backward)
      ctx.out_adj_vec = Desc{nullptr, 0};
    else
      ctx.out_adj_vec =
          Desc{s->out_adj >= 0 ? adj + s->out_adj : nullptr, s->out_adj_len};
  }
  if (c->fn < 64) f->ctx_bound |= uint64_t{1} << c->fn;
  return 0;
}

// fold_add of stanlir_interp.cpp on the target.
void h_fold_lp(IrFrame* f, double x) noexcept {
  double& c = f->lp;
  double& e = f->lp_comp;
  const double s = c + x;
  if (std::isfinite(s)) {
    double err = two_sum_error(c, x, s);
    if (!std::isfinite(err))
      err = 2.0 * two_sum_error(0.5 * c, 0.5 * x, 0.5 * s);
    e += err;
  }
  c = s;
}

// c += x, compensated into e when e is non-null (fold_each's Acc).
void h_fold_cell(double* c, double* e, double x) noexcept {
  if (!e) {
    *c += x;
    return;
  }
  const double s = *c + x;
  if (std::isfinite(s)) {
    double err = two_sum_error(*c, x, s);
    if (!std::isfinite(err))
      err = 2.0 * two_sum_error(0.5 * *c, 0.5 * x, 0.5 * s);
    *e += err;
  }
  *c = s;
}

// The interpreter's compensated UnaryRule (fold_each): per element,
// t = -0.0 + pullback, then a compensated add into its cell.
int32_t h_adj_unary_fold(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    double* const c = f->adj + r->ca;
    double* const e = r->ea >= 0 ? f->adj + r->ea : nullptr;
    const double* const xv = f->vals + r->va;
    const double* const yv = f->vals + r->vy;
    const double* const sv = f->vals + r->vseed;
    const UnaryOp uop = (UnaryOp)(r->op_aux & 0xFFFFu);
    const uint32_t uaux = r->op_aux >> 16;
    for (int64_t n = 0; n < r->len; ++n) {
      double t = -0.0;
      unary_pullback(uop, uaux, xv[n], yv[n], sv[n], t);
      const int64_t i = r->sa ? n : 0;
      h_fold_cell(c + i, e ? e + i : nullptr, t);
    }
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_tape_grow(IrFrame* f, int32_t which, int64_t need) noexcept {
  try {
    f->tape.grow(which, need);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_push_bit(IrFrame* f, double c) noexcept {
  try {
    f->tape.push_bit(c != 0.0);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_push_trip(IrFrame* f, int64_t t) noexcept {
  try {
    f->tape.push_trip(t);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

void h_copy(double* dst, const double* src, int64_t n) noexcept {
  std::memmove(dst, src, (size_t)n * sizeof(double));
}

void h_zero(double* dst, int64_t n) noexcept {
  std::memset(dst, 0, (size_t)n * sizeof(double));
}

double* h_block_bank(IrFrame* f, int64_t bytes) noexcept {
  auto* cache = f ? static_cast<FrameOpCache*>(f->op_cache) : nullptr;
  if (!cache) {
    try {
      throw std::logic_error("StanLIR: h_block_bank requires bound op_cache");
    } catch (...) {
      if (f) store_exception(f);
      return nullptr;
    }
  }
  if (cache->block_bank_cap >= bytes) return cache->block_bank;
  try {
    const int64_t n = bytes / 8 + 16;
    cache->block_bank_raw.reset(new double[(size_t)n]());
    cache->block_bank = reinterpret_cast<double*>(
        (reinterpret_cast<uintptr_t>(cache->block_bank_raw.get()) + 63) &
        ~uintptr_t{63});
    cache->block_bank_cap = bytes;
    return cache->block_bank;
  } catch (...) {
    cache->block_bank_cap = 0;
    cache->block_bank = nullptr;
    store_exception(f);
    return nullptr;
  }
}

int32_t h_blk_call(IrFrame* f, const BlkCall* c) noexcept {
  try {
    double* const* p = const_cast<double* const*>(c->p);
    switch (c->kind) {
      case 0:
        reinterpret_cast<blk::UnaryLoop>(c->fn)(p[0], p[1], c->n,
                                                (uint32_t)c->aux);
        break;
      case 1:
        reinterpret_cast<blk::BinaryLoop>(c->fn)(p[0], p[1], p[2], c->n);
        break;
      case 2:
        reinterpret_cast<blk::UnaryPbLoop>(c->fn)(p[0], p[1], p[2], p[3], c->n,
                                                  (uint32_t)c->aux);
        break;
      default:
        reinterpret_cast<blk::BinaryPbLoop>(c->fn)(p[0], p[1], p[2], p[3], p[4],
                                                   p[5], c->n, (uint8_t)c->aux);
        break;
    }
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

namespace {
template <UnaryOp op>
double pure_u(double x) noexcept {
  return unary_value_of<op>(0, x);
}
template <BinaryOp op>
double pure_b(double a, double b) noexcept {
  return binary_value_of<op>(a, b);
}
}  // namespace

PureUnary pure_unary(uint16_t op, uint32_t aux) noexcept {
  switch ((UnaryOp)op) {
    case UnaryOp::Exp:
      return &pure_u<UnaryOp::Exp>;
    case UnaryOp::Log:
      return &pure_u<UnaryOp::Log>;
    case UnaryOp::Log1p:
      return aux == kLog1pChecked ? nullptr : &pure_u<UnaryOp::Log1p>;
    case UnaryOp::Expm1:
      return &pure_u<UnaryOp::Expm1>;
    case UnaryOp::Sin:
      return &pure_u<UnaryOp::Sin>;
    case UnaryOp::Cos:
      return &pure_u<UnaryOp::Cos>;
    case UnaryOp::Tan:
      return &pure_u<UnaryOp::Tan>;
    case UnaryOp::Tanh:
      return &pure_u<UnaryOp::Tanh>;
    case UnaryOp::Sinh:
      return &pure_u<UnaryOp::Sinh>;
    case UnaryOp::Cosh:
      return &pure_u<UnaryOp::Cosh>;
    case UnaryOp::Atan:
      return &pure_u<UnaryOp::Atan>;
    case UnaryOp::Asin:
      return &pure_u<UnaryOp::Asin>;
    case UnaryOp::Acos:
      return &pure_u<UnaryOp::Acos>;
    case UnaryOp::Erf:
      return &pure_u<UnaryOp::Erf>;
    case UnaryOp::Erfc:
      return &pure_u<UnaryOp::Erfc>;
    case UnaryOp::InvLogit:
      return &pure_u<UnaryOp::InvLogit>;
    case UnaryOp::Logit:
      return &pure_u<UnaryOp::Logit>;
    case UnaryOp::Log1pExp:
      return &pure_u<UnaryOp::Log1pExp>;
    default:
      return nullptr;
  }
}

PureBinary pure_binary(uint16_t op) noexcept {
  switch ((BinaryOp)op) {
    case BinaryOp::Pow:
      return &pure_b<BinaryOp::Pow>;
    case BinaryOp::Fmax:
      return &pure_b<BinaryOp::Fmax>;
    case BinaryOp::Fmin:
      return &pure_b<BinaryOp::Fmin>;
    case BinaryOp::Atan2:
      return &pure_b<BinaryOp::Atan2>;
    case BinaryOp::Hypot:
      return &pure_b<BinaryOp::Hypot>;
    case BinaryOp::LogSumExp:
      return &pure_b<BinaryOp::LogSumExp>;
    case BinaryOp::MultiplyLog:  // stan::math::multiply_log does not throw
      return &pure_b<BinaryOp::MultiplyLog>;
    default:
      return nullptr;
  }
}

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_CPPJIT_FRONTEND
