// The C-ABI helpers that code from the C++ JIT calls (see jit_cpp.hpp).
// Kept apart from jit_lower.cpp because they include Stan Math through
// stanlir_semantics.hpp. None of them throws: an exception is stored in the
// frame and the helper returns 1.
#include <stanli/stanlir_udf.hpp>
#include <veclift/exec.hpp>
#include "jit_veclift.hpp"
// A build without the JIT (jit_veclift.hpp: STANLI_CPPJIT_FRONTEND) compiles
// this file to nothing.
#ifdef STANLI_CPPJIT_FRONTEND

#include "stanlir_block_prog.hpp"
#include "stanlir_kernel_exec.hpp"
#include "stanlir_vm_vec.hpp"

#include <stanli/kernel_call.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/poison_scratch.hpp>
#include <stanli/stanlir_semantics.hpp>

#include <cmath>
#include <cstring>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <type_traits>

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

// The unary and binary ops whose pullback helpers below are compiled for
// the op (the hot ops where avoiding the per-element switch matters; the
// heavier/rarer ops share the kAnyOp copy, which switches per element).
// clang-format off
#define STANLI_PB_UNARY_OPS(X)                                        \
  X(Neg) X(Exp) X(Log) X(Log1p) X(Log1m) X(Sqrt) X(Square) X(Fabs)    \
  X(Inv) X(InvLogit) X(Log1pExp) X(Lgamma) X(Digamma)
#define STANLI_PB_BINARY_OPS(X) \
  X(Div) X(Pow) X(Fmax) X(Fmin) X(LogSumExp) X(MultiplyLog)
// clang-format on

// The helper H<OP> for the op `op`, or H<kAnyOp> for an op without one.
template <typename H>
const void* unary_helper(UnaryOp op) {
  switch (op) {
#define STANLI_U(X) \
  case UnaryOp::X:  \
    return H::template of<(int)UnaryOp::X>();
    STANLI_PB_UNARY_OPS(STANLI_U)
#undef STANLI_U
    default:
      return H::template of<vmvec::kAnyOp>();
  }
}
template <typename H>
const void* binary_helper(BinaryOp op) {
  switch (op) {
#define STANLI_B(X) \
  case BinaryOp::X: \
    return H::template of<(int)BinaryOp::X>();
    STANLI_PB_BINARY_OPS(STANLI_B)
#undef STANLI_B
    default:
      return H::template of<vmvec::kAnyOp>();
  }
}

// vm_adj_unary_v and vm_adj_bin_gen, with the op fixed at compile time
// unless OP is kAnyOp.
template <int OP>
int32_t h_adj_unary_of(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    const vmvec::VmUnaryVRule v{
        off32(r->ca),     off32(r->va), off32(r->vy), off32(r->vseed),
        (uint32_t)r->len, r->op_aux,    r->ow};
    if constexpr (OP == vmvec::kAnyOp)
      vmvec::vm_adj_unary_v(v, f->vals, f->adj);
    else
      vmvec::adj_unary_v<OP>(v, f->vals, f->adj);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

template <int OP>
int32_t h_adj_bin_of(IrFrame* f, const AdjRuleSlot* r) noexcept {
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
    if constexpr (OP == vmvec::kAnyOp)
      vmvec::vm_adj_bin_gen(v, f->vals, f->adj);
    else
      vmvec::adj_bin_v<OP>(v, f->vals, f->adj);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

struct AdjUnaryV {
  template <int OP>
  static const void* of() {
    return (const void*)&h_adj_unary_of<OP>;
  }
};
struct AdjBinV {
  template <int OP>
  static const void* of() {
    return (const void*)&h_adj_bin_of<OP>;
  }
};
}  // namespace

const void* adj_unary_v_fn(uint32_t op_aux) {
  return unary_helper<AdjUnaryV>((UnaryOp)(op_aux & 0xFFFFu));
}

// Add, Sub and Mul have their own loops in vm_adj_bin_gen.
const void* adj_bin_v_fn(uint32_t op) {
  return binary_helper<AdjBinV>((BinaryOp)op);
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

void h_adj_fma_fold_alias(IrFrame* f, const AdjRuleSlot* r) noexcept {
  const vmvec::VmFmaFoldRule v{
      off32(r->ca),    off32(r->ea),
      off32(r->cb),    off32(r->eb),
      off32(r->cc),    off32(r->ec),
      off32(r->va),    off32(r->vb),
      off32(r->vseed), (uint32_t)r->len,
      r->sa,           r->sb,
      r->sc,           (uint8_t)((r->neg_p ? 1u : 0u) | (r->neg_c ? 2u : 0u))};
  vmvec::vm_adj_fma_fold_alias(v, f->vals, f->adj);
}

int32_t h_log_mix_v(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    const double* const v = f->vals;
    vmvec::log_mix_val_loop(f->vals + r->vy, v + r->va, v + r->vb, v + r->vc,
                            r->len, r->sa, r->sb, r->sc);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_log_mix_pb(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    const double* const v = f->vals;
    vmvec::log_mix_pb_loop(v + r->va, v + r->vb, v + r->vc, v + r->vy,
                           v + r->vseed, r->ca >= 0 ? f->adj + r->ca : nullptr,
                           r->cb >= 0 ? f->adj + r->cb : nullptr,
                           r->cc >= 0 ? f->adj + r->cc : nullptr, r->len, r->sa,
                           r->sb, r->sc, r->ow != 0);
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
    vmvec::velem_bin_dispatch(y, a, b, len, (BinaryOp)s->op,
                              (uint8_t)s->strides, s->alias != 0);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_copy_parallel(IrFrame* f, const CopyParallelSlot* s) noexcept {
  try {
    size_t total = 0;
    for (const CopyPair& p : s->pairs) total += (size_t)p.len;
    double small[256];
    std::unique_ptr<double[]> big;
    double* buf = small;
    if (total > 256) {
      big = std::make_unique<double[]>(total);
      buf = big.get();
    }
    vmvec::copy_parallel_pairs(f->vals, s->pairs.data(), s->pairs.size(), buf);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

namespace {
bool is_udf_charge_op(OpKind k) noexcept {
  return k == OpKind::TapePushF64 || k == OpKind::TapePushBit ||
         k == OpKind::DynAlloc || k == OpKind::DynStore ||
         k == OpKind::DynMaterialize || k == OpKind::DynView ||
         k == OpKind::DynGather || k == OpKind::DynScatterAdd ||
         k == OpKind::DynScatterAssign || k == OpKind::CallKernel;
}

const void* resolve_jit_udf(const void* ctx, uint32_t fn_idx) noexcept {
  const auto* code = static_cast<const Code*>(ctx);
  if (!code || fn_idx >= code->udf_slot.size()) return nullptr;
  const uint32_t slot = code->udf_slot[fn_idx];
  if (slot == kNone || slot >= code->udf_has.size() || !code->udf_has[slot])
    return nullptr;
  const ExecMem* em = code->current();
  if (!em || slot >= em->udf_fn.size()) return nullptr;
  return em->udf_fn[slot];
}

int32_t call_jit_udf(const void* fn_ptr, IrFrame* child_frame) noexcept {
  const auto fn = reinterpret_cast<EntryFn>(const_cast<void*>(fn_ptr));
  return veclift::call_entry(fn, child_frame, nullptr);
}
}  // namespace

int32_t h_dyn_op(IrFrame* f, uint32_t fn_idx, uint32_t op_id) noexcept {
  const Module& m = *static_cast<const Module*>(f->module);
  const int32_t rc = interpret_op(m, fn_idx, *f, OpId{op_id});
  if (rc == 0 && f->udf_ctx && is_udf_charge_op(m.op(OpId{op_id}).kind))
    return udf_poll_active(*f);
  return rc;
}

int32_t h_call_udf_jit(IrFrame* f, uint32_t fn_idx, uint32_t op_id,
                       const void* code_ptr) noexcept {
  const Module& m = *static_cast<const Module*>(f->module);
  return exec_call_udf_native(m, fn_idx, *f, OpId{op_id}, code_ptr,
                              &resolve_jit_udf, &call_jit_udf);
}

int32_t h_udf_poll(IrFrame* f) noexcept { return f ? udf_poll_active(*f) : 0; }

int32_t h_dyn_assign(IrFrame* f, const DynAssignSlot* s) noexcept {
  const Module& m = *static_cast<const Module*>(f->module);
  return interpret_assign_values(m, s->fn_idx, *f, s->src.data(), s->dst.data(),
                                 s->src.size(), s->parallel != 0);
}

int32_t h_message(IrFrame* f, const MessageSlot* s) noexcept {
  try {
    const Module& m = *static_cast<const Module*>(f->module);
    const size_t n = s->offs.size();
    std::vector<const double*> values(n);
    for (size_t k = 0; k < n; ++k) values[k] = f->vals + s->offs[k];
    exec_op_message(m, *f, s->kind, s->aux, n, values.data(), s->lens.data());
    return s->kind == 0 ? 0 : 1;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_insert_vec(IrFrame* f, const InsertVecSlot* s) noexcept {
  try {
    vmvec::insert_vec_apply(f->vals, s->x_off, s->y_off, s->v_off, s->idx_off,
                            s->size, s->lv, s->n_idx, s->save_old != 0,
                            f->tape);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_throw_index(IrFrame* f, double raw, int64_t size) noexcept {
  try {
    (void)vmvec::checked_index_value(raw, size);
    throw std::out_of_range("index out of range");
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_throw_check_index(IrFrame* f, double raw, int64_t size,
                            uint32_t sub) noexcept {
  try {
    const Module& m = *static_cast<const Module*>(f->module);
    exec_check_index_fail(m, raw, size, sub);
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_throw_cast_i32(IrFrame* f) noexcept {
  try {
    throw std::domain_error("StanLIR: real value out of the range of int");
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_throw_range(IrFrame* f) noexcept {
  try {
    throw std::domain_error("logical range exceeds graph capacity");
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_throw_tape_underflow(IrFrame* f, int32_t which) noexcept {
  try {
    switch (which) {
      case 0:
        throw std::logic_error("StanLIR: f64 tape underflow");
      case 1:
        throw std::logic_error("StanLIR: bit tape underflow");
      case 2:
        throw std::logic_error("StanLIR: trip tape underflow");
      default:
        throw std::logic_error("StanLIR: scratch underflow");
    }
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_throw_logic(IrFrame* f, const char* msg) noexcept {
  try {
    throw std::logic_error(msg);
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_throw_invalid_arg(IrFrame* f, const char* msg) noexcept {
  try {
    throw std::invalid_argument(msg);
  } catch (...) {
    return store_exception(f);
  }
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

// The VM's AdjUnaryGenS and vm_adj_bin_gen for one element, with the op
// fixed at compile time unless OP is kAnyOp.
namespace {
template <int OP>
int32_t h_unary_pb_of(IrFrame* f, uint32_t aux, uint32_t ow, double x, double y,
                      double t, double* cell) noexcept {
  try {
    double acc = ow ? 0.0 : *cell;
    vmvec::unary_pb<OP>(aux, x, y, t, acc);
    *cell = acc;
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

template <int OP>
int32_t h_binary_pb_of(IrFrame* f, const BinRule* r) noexcept {
  try {
    const double* vals = f->vals;
    double* adj = f->adj;
    double* ca = r->ca >= 0 ? adj + r->ca : nullptr;
    double* cb = r->cb >= 0 ? adj + r->cb : nullptr;
    const double a = vals[r->va], b = vals[r->vb], y = vals[r->vy],
                 s = vals[r->vs];
    const BinaryOp bop = (BinaryOp)r->bop;
    if (r->ow) {
      double ra = 0.0, rb = 0.0;
      vmvec::binary_pb<OP>(bop, r->law, a, b, y, s, ra, rb);
      if (ca) *ca = ra;
      if (cb) *cb = rb;
    } else {
      double sink_a = 0.0, sink_b = 0.0;
      double& ra = ca ? *ca : sink_a;
      double& rb = cb ? *cb : sink_b;
      vmvec::binary_pb<OP>(bop, r->law, a, b, y, s, ra, rb);
    }
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

struct UnaryPb {
  template <int OP>
  static const void* of() {
    return (const void*)&h_unary_pb_of<OP>;
  }
};
struct BinaryPb {
  template <int OP>
  static const void* of() {
    return (const void*)&h_binary_pb_of<OP>;
  }
};
}  // namespace

const void* unary_pb_fn(uint32_t aux) {
  return unary_helper<UnaryPb>((UnaryOp)(aux & 0xFFFFu));
}

const void* binary_pb_fn(uint32_t op) {
  switch ((BinaryOp)op) {
    case BinaryOp::Add:
      return BinaryPb::of<(int)BinaryOp::Add>();
    case BinaryOp::Sub:
      return BinaryPb::of<(int)BinaryOp::Sub>();
    case BinaryOp::Mul:
      return BinaryPb::of<(int)BinaryOp::Mul>();
    default:
      return binary_helper<BinaryPb>((BinaryOp)op);
  }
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
// The views of the call's context, as the interpreter's bind_kernel_views
// sets them; a forward call has no adjoints.
void bind_views(IrFrame* f, const KernelSlot* s, KernelCtx& ctx,
                bool backward) {
  double* adj = f->adj;
  for (int k = 0; k < s->n; ++k) {
    ctx.in[k] = Desc{kin(f, s, k), s->in_len[k]};
    ctx.in_adj[k] = backward
                        ? Desc{s->in_adj[k] >= 0 ? adj + s->in_adj[k] : nullptr,
                               s->in_adj_len[k]}
                        : Desc{nullptr, 0};
  }
  ctx.n_in = s->n;
  ctx.out = Desc{f->vals + s->out_off, s->out_len};
  ctx.out2 = s->out2_off >= 0 ? Desc{f->vals + s->out2_off, s->out2_len}
                              : Desc{nullptr, 0};
  ctx.out_adj_vec =
      backward
          ? Desc{s->out_adj >= 0 ? adj + s->out_adj : nullptr, s->out_adj_len}
          : Desc{nullptr, 0};
}

// The output seeds of a backward call.
void bind_seeds(IrFrame* f, const KernelSlot* s, KernelCtx& ctx) {
  ctx.out_adj =
      s->out_adj >= 0 && s->out_adj_len > 0 ? f->adj[s->out_adj] : 0.0;
  ctx.out2_adj =
      s->out2_off >= 0 && s->out2_adj >= 0 ? f->adj[s->out2_adj] : 0.0;
}

int32_t kernel_call(IrFrame* f, const KernelSlot* s) noexcept {
  try {
    const Module& m = *static_cast<const Module*>(f->module);
    const KernelSite& site = m.sites[s->site];
    const KernelCall call = (KernelCall)s->call;
    bool pushed_state = false;
    KernelState* const state =
        acquire_kernel_state(*f, s->site, site, call, pushed_state);
    KernelCtx& ctx = f->ctxs[s->site];
    init_kernel_ctx_meta(ctx, site, s->unit_seed, f->eval_state, state);
    TapeArena& tape = f->tape;
    const bool backward =
        call != KernelCall::Forward && call != KernelCall::ForwardSaveScratch;
    bind_views(f, s, ctx, backward);
    const int64_t len = s->scratch_len;
    if (backward) {
      bind_seeds(f, s, ctx);
      ctx.scratch = len > 0 ? tape_pop_scratch(tape, len,
                                               call == KernelCall::BackwardRead)
                            : nullptr;
      return stanli_ir_call(&ctx, site.backward, f);
    }
    ctx.out_adj = 0.0;
    ctx.out2_adj = 0.0;
    const int64_t saved_top = tape.f64_top;
    int64_t pad = 0;
    ctx.scratch = tape_alloc_scratch(tape, len, pad);
    const int32_t status = stanli_ir_call(&ctx, site.forward, f);
    if (status != 0) return status;
    tape_commit_scratch(tape, saved_top, len, pad,
                        call == KernelCall::ForwardSaveScratch);
    commit_kernel_state(*f, s->site, pushed_state);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

// The interpreter's exec_kernel_fold.
int32_t kernel_fold(IrFrame* f, const KernelSlot* s) noexcept {
  try {
    if (s->fold_direct) {
      const Module& m = *static_cast<const Module*>(f->module);
      const KernelSite& site = m.sites[s->site];
      KernelCtx& ctx = f->ctxs[s->site];
      init_kernel_ctx_meta(ctx, site, s->unit_seed, f->eval_state, nullptr);
      bind_views(f, s, ctx, true);
      bind_seeds(f, s, ctx);
      ctx.scratch = f->adj + s->fold[0].comp;
      site.backward(ctx);
      ctx.scratch = nullptr;
      return 0;
    }
    return run_kernel_fold_cells(f->adj, s->fold, s->n_fold,
                                 [&] { return kernel_call(f, s); });
  } catch (...) {
    return store_exception(f);
  }
}
}  // namespace

int32_t h_kernel(IrFrame* f, const KernelSlot* s) noexcept {
  const int32_t rc = s->n_fold > 0 ? kernel_fold(f, s) : kernel_call(f, s);
  if (rc == 0 && f->udf_ctx) return udf_poll_active(*f);
  return rc;
}

int32_t h_density_bwd_fold(IrFrame* f, const DensityBwdSlot* s) noexcept {
  try {
    const auto run = [&]() -> int32_t {
      density_bwd_apply(
          f->tape, s->scratch_len, s->is_read != 0, s->ow != 0,
          s->out_adj >= 0 ? f->adj + s->out_adj : nullptr, [&](auto&& apply) {
            for (int k = 0; k < s->n_args; ++k)
              apply(f->adj + s->arg_cell[k], s->arg_off[k], s->arg_len[k]);
          });
      return 0;
    };
    if (s->n_fold == 0) return run();
    return run_kernel_fold_cells(f->adj, s->fold, s->n_fold, run);
  } catch (...) {
    return store_exception(f);
  }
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
  for (const KernelSlot* s : c->ops) {
    KernelCtx& ctx = f->ctxs[s->ctx];
    init_kernel_ctx_meta(ctx, m.sites[s->site], s->unit_seed, f->eval_state,
                         f->states ? f->states[s->site] : nullptr);
    ctx.scratch = nullptr;
    ctx.out_adj = 0.0;
    ctx.out2_adj = 0.0;
    bind_views(f, s, ctx, s->call >= (uint8_t)KernelCall::BackwardPop);
  }
  if (c->fn < 64) f->ctx_bound |= uint64_t{1} << c->fn;
  return 0;
}

// c += x, compensated into e when e is non-null (ColdCtx::exec_adj_accum's
// Acc).
void h_fold_cell(double* c, double* e, double x) noexcept {
  vmvec::fold_cell(c, e, x);
}

// The interpreter's compensated UnaryRule (ColdCtx::exec_adj_accum): per
// element, t = -0.0 + pullback, then a compensated add into its cell.
int32_t h_adj_unary_fold(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    vmvec::adj_unary_fold_loop(
        (UnaryOp)(r->op_aux & 0xFFFFu), r->op_aux >> 16, f->vals + r->va,
        f->vals + r->vy, f->vals + r->vseed, f->adj + r->ca,
        r->ea >= 0 ? f->adj + r->ea : nullptr, r->len, r->sa);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_adj_bin_fold(IrFrame* f, const AdjRuleSlot* r) noexcept {
  try {
    double* const adj = f->adj;
    vmvec::adj_binary_fold_loop(
        (BinaryOp)r->op_aux, r->law, f->vals + r->va, f->vals + r->vb,
        f->vals + r->vy, f->vals + r->vseed, r->ca >= 0 ? adj + r->ca : nullptr,
        r->cb >= 0 ? adj + r->cb : nullptr, r->ea >= 0 ? adj + r->ea : nullptr,
        r->eb >= 0 ? adj + r->eb : nullptr, r->len, r->sa, r->sb);
    return 0;
  } catch (...) {
    return store_exception(f);
  }
}

int32_t h_tape_grow(IrFrame* f, int32_t which, int64_t need) noexcept {
  try {
    f->tape.grow(which, need);
    return f->udf_ctx ? udf_poll_active(*f) : 0;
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

#ifdef STANLI_HAVE_POISON_SCRATCH
static inline void poison_block_bank(double* ptr, int64_t bytes) noexcept {
  if (!ptr || bytes <= 0 || !poison_scratch_enabled()) return;
  const size_t ub = static_cast<size_t>(bytes);
  poison_doubles_unchecked(ptr, ub / sizeof(double));
  if (const size_t rem = ub % sizeof(double); rem != 0)
    poison_bytes_unchecked(reinterpret_cast<unsigned char*>(ptr) + (ub - rem),
                           rem);
}
#else
static inline void poison_block_bank(double*, int64_t) noexcept {}
#endif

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
  if (cache->block_bank_cap >= bytes) {
    poison_block_bank(cache->block_bank, bytes);
    return cache->block_bank;
  }
  try {
    const int64_t n = bytes / 8 + 16;
    cache->block_bank_raw.reset(new double[(size_t)n]());
    cache->block_bank = reinterpret_cast<double*>(
        (reinterpret_cast<uintptr_t>(cache->block_bank_raw.get()) + 63) &
        ~uintptr_t{63});
    cache->block_bank_cap = bytes;
    if (f->udf_ctx && udf_poll_active(*f) != 0) return nullptr;
    poison_block_bank(cache->block_bank, bytes);
    return cache->block_bank;
  } catch (...) {
    cache->block_bank_cap = 0;
    cache->block_bank = nullptr;
    store_exception(f);
    return nullptr;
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
    case UnaryOp::Lgamma:
      return &pure_u<UnaryOp::Lgamma>;
    case UnaryOp::Erf:
      return &pure_u<UnaryOp::Erf>;
    case UnaryOp::Erfc:
      return &pure_u<UnaryOp::Erfc>;
    case UnaryOp::Digamma:
      return &pure_u<UnaryOp::Digamma>;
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

double std_log_pure(double x) noexcept { return std::log(x); }
double std_fma_pure(double a, double b, double c) noexcept {
  return std::fma(a, b, c);
}
double erfc_slope_pure(double x) noexcept {
  return block_math::erfc_slope_scalar(x);
}
double digamma_pure(double x) noexcept { return block_math::digamma_scalar(x); }
double phi_unchecked_pure(double x) noexcept {
  return block_math::Phi_unchecked_scalar(x);
}
double inv_phi_unchecked_pure(double x) noexcept {
  return block_math::inv_Phi_unchecked_scalar(x);
}
double lbeta_unchecked_pure(double a, double b) noexcept {
  // Call the single out-of-line definition in block_math.cpp to avoid both
  // duplicating lbeta_unchecked_scalar (~11.7 KB) here and paying
  // block_lbeta's overlap/dispatch/loop overhead for nb == 1.
  return block_math::lbeta_unchecked_scalar_fn(a, b);
}

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_CPPJIT_FRONTEND
