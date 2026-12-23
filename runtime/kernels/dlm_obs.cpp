#include <stanli/eigen_instances.hpp>  // first: see the header

#include "dlm_obs_impl.hpp"

#include <vector>

namespace stanli {
namespace dlm {
namespace {

// The closed-form backward reads the forward's stash. When the forward kept
// none (no scratch), or its value or the seed is not finite, replay the
// forward into a local stash and run the same backward on it, so a NaN or
// infinity in the inputs propagates through the same closed form as finite
// values do. A non-finite seed multiplies the gradient at seed 1, so each
// adjoint is the seed times its gradient (NaN where that gradient is 0).
void gaussian_dlm_obs_bwd_replay(KernelCtx& ctx, const DlmDims& d) {
  const int64_t per_step =
      d.v_matrix ? mat_per_step(d.n, d.r) : vec_per_step(d.n, d.r);
  ScratchMark scratch(ctx_scratch(ctx));
  const size_t stash_len = static_cast<size_t>(d.T * per_step);
  double* stash = scratch.arena()->alloc<double>(stash_len);
  const double* p = ctx.in[1].data;
  const double* const F_ptr = p;
  p += d.n * d.r;
  const double* const G_ptr = p;
  p += d.n * d.n;
  const double* const V_ptr = p;
  p += d.v_size;
  const double* const W_ptr = p;
  p += d.n * d.n;
  const double* const m0_ptr = p;
  p += d.n;
  const double* const C0_ptr = p;
  KernelCtx replay = ctx;
  replay.scratch = stash;
  const bool unit_seed = !std::isfinite(ctx.out_adj);
  double* y_grad = nullptr;
  double* packed_grad = nullptr;
  if (unit_seed) {
    replay.out_adj = 1.0;
    if (ctx.in_adj[0].data) {
      y_grad = scratch.arena()->alloc_zero<double>(
          static_cast<size_t>(ctx.in[0].len));
      replay.in_adj[0].data = y_grad;
    }
    if (ctx.in_adj[1].data) {
      packed_grad = scratch.arena()->alloc_zero<double>(
          static_cast<size_t>(ctx.in[1].len));
      replay.in_adj[1].data = packed_grad;
    }
  }
  if (d.v_matrix) {
    mat_forward(replay, d, true, ctx.in[0].data, F_ptr, G_ptr, V_ptr, W_ptr,
                m0_ptr, C0_ptr);
    mat_backward(replay, d, F_ptr, G_ptr);
  } else {
    vec_forward(replay, d, true, ctx.in[0].data, F_ptr, G_ptr, V_ptr, W_ptr,
                m0_ptr, C0_ptr);
    vec_backward(replay, d, F_ptr, G_ptr);
  }
  if (!unit_seed) return;
  if (y_grad) {
    for (int64_t i = 0; i < ctx.in[0].len; ++i)
      ctx.in_adj[0].data[i] += ctx.out_adj * y_grad[i];
  }
  if (packed_grad) {
    for (int64_t i = 0; i < ctx.in[1].len; ++i)
      ctx.in_adj[1].data[i] += ctx.out_adj * packed_grad[i];
  }
}

}  // namespace
}  // namespace dlm

using namespace dlm;

int64_t gaussian_dlm_obs_scratch_size(const KernelShape& shape) {
  if (shape.n_idata < 4 || shape.idata == nullptr) return 0;
  const int64_t r = shape.idata[0];
  const int64_t T = shape.idata[1];
  const int64_t n = shape.idata[2];
  const bool v_matrix = shape.idata[3] != 0;
  const bool propto = (shape.variant & 1u) != 0;
  const bool active = (shape.variant & kMatrixActiveForward) != 0;
  const bool include_body = !propto || active;
  if (!include_body || r <= 0 || T <= 0 || n <= 0) return 0;

  int64_t nn = 0, rr = 0, nr = 0;
  if (mul_overflow(n, n, &nn) || mul_overflow(r, r, &rr) ||
      mul_overflow(n, r, &nr)) {
    throw std::overflow_error("gaussian_dlm_obs_lpdf: scratch size overflow");
  }

  int64_t per_step = 0;
  if (v_matrix) {
    int64_t t1 = 0, t2 = 0, t3 = 0;
    if (mul_overflow(2, n, &t1) || add_overflow(t1, r, &t1) ||
        mul_overflow(2, nn, &t2) || add_overflow(t1, t2, &t3) ||
        add_overflow(t3, rr, &t3) || add_overflow(t3, nr, &per_step)) {
      throw std::overflow_error("gaussian_dlm_obs_lpdf: scratch size overflow");
    }
  } else {
    int64_t sub = 0, rsub = 0, hdr = 0;
    if (mul_overflow(2, n, &sub) || add_overflow(sub, nn, &sub) ||
        add_overflow(sub, 3, &sub) || mul_overflow(r, sub, &rsub) ||
        add_overflow(n, nn, &hdr) || add_overflow(hdr, rsub, &per_step)) {
      throw std::overflow_error("gaussian_dlm_obs_lpdf: scratch size overflow");
    }
  }

  int64_t total = 0;
  if (mul_overflow(T, per_step, &total)) {
    throw std::overflow_error("gaussian_dlm_obs_lpdf: scratch size overflow");
  }
  return total;
}

void gaussian_dlm_obs_fwd(KernelCtx& ctx) {
  const DlmDims d = parse_dims_or_throw(ctx);

  const double* const y_ptr = ctx.in[0].data;
  const double* p = ctx.in[1].data;
  const double* const F_ptr = p;
  p += d.n * d.r;
  const double* const G_ptr = p;
  p += d.n * d.n;
  const double* const V_ptr = p;
  p += d.v_size;
  const double* const W_ptr = p;
  p += d.n * d.n;
  const double* const m0_ptr = p;
  p += d.n;
  const double* const C0_ptr = p;

  validate_inputs(d, y_ptr, F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr, C0_ptr);

  if (d.r == 0 || d.T == 0 || !d.include_body) {
    ctx.out.data[0] = 0.0;
    return;
  }

  const bool need_stash =
      ctx.scratch != nullptr && !values_only(ctx) &&
      !(ctx.eval_state != nullptr && ctx.eval_state->no_reverse);
  double lp = 0.0;

  if (d.v_matrix) {
    lp = mat_forward(ctx, d, need_stash, y_ptr, F_ptr, G_ptr, V_ptr, W_ptr,
                     m0_ptr, C0_ptr);
  } else {
    lp = vec_forward(ctx, d, need_stash, y_ptr, F_ptr, G_ptr, V_ptr, W_ptr,
                     m0_ptr, C0_ptr);
  }

  ctx.out.data[0] = lp;
}

void gaussian_dlm_obs_bwd(KernelCtx& ctx) {
  const bool need_y = ctx.in_adj[0].data != nullptr;
  const bool need_packed = ctx.in_adj[1].data != nullptr;
  if (!need_y && !need_packed) return;

  const DlmDims d = parse_dims_or_throw(ctx);
  if (!d.include_body || d.r == 0 || d.T == 0 || d.n == 0) return;

  if (!std::isfinite(ctx.out_adj) || ctx.out.data == nullptr ||
      !std::isfinite(ctx.out.data[0]) || ctx.scratch == nullptr) {
    gaussian_dlm_obs_bwd_replay(ctx, d);
    return;
  }
  if (ctx.out_adj == 0.0) return;

  const double* const F_ptr = ctx.in[1].data;
  const double* const G_ptr = F_ptr + d.n * d.r;

  if (d.v_matrix) {
    mat_backward(ctx, d, F_ptr, G_ptr);
  } else {
    vec_backward(ctx, d, F_ptr, G_ptr);
  }
}

Kernel make_gaussian_dlm_obs_kernel() {
  Kernel k{gaussian_dlm_obs_fwd, gaussian_dlm_obs_bwd,
           gaussian_dlm_obs_scratch_size};
  k.derivative_mechanism = "closed form";
  return k;
}

}  // namespace stanli
