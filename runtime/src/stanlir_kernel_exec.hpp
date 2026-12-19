// What every engine does around a kernel call (CallKernel and Rng ops): the
// KernelCtx fields that come from the site, the aligned scratch on the f64
// tape, the compensated fold of a call's adjoint terms, and the backward of
// a density kernel. Shared by the interpreter (stanlir_interp.cpp) and the
// C++ JIT's helpers (jit_helpers.cpp), so that both give the same bits.
// Internal to the runtime.
#ifndef STANLI_STANLIR_KERNEL_EXEC_HPP
#define STANLI_STANLIR_KERNEL_EXEC_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include "stanlir_block_prog.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace stanli {
namespace ir {

// The fields of a call's context that come from its site (and the op's
// unit_seed flags): all of them but the views and the scratch.
inline void init_kernel_ctx_meta(KernelCtx& ctx, const KernelSite& site,
                                 uint8_t unit_seed, EvalState* eval_state,
                                 KernelState* state) {
  ctx.variant = site.variant;
  ctx.idata = site.idata.empty() ? nullptr : site.idata.data();
  ctx.n_idata = (int64_t)site.idata.size();
  ctx.udata = site.udata.get();
  ctx.eval_state = eval_state;
  ctx.unit_seed = unit_seed;
  ctx.state = state;
  ctx.dyn_lengths = site.dyn_lengths;
  ctx.dyn_extent_in = site.dyn_lengths ? site.dyn_extent_in : (int8_t)-1;
  ctx.dyn_capacity = site.dyn_lengths ? site.dyn_capacity : 0;
}

// Acquires the KernelState for one kernel call. Non-loop stateful sites use
// the single slot in f.states; sites with state_stack enabled acquire a pooled
// LIFO slot on ForwardSaveScratch (committed only after forward succeeds) and
// pop/read it on BackwardPop/BackwardRead. Plain Forward calls stay on the
// single slot so inactive/values-only calls never push or clobber saved trips.
inline KernelState* acquire_kernel_state(IrFrame& f, uint32_t site_idx,
                                         const KernelSite& site,
                                         KernelCall call, bool& pushed_state) {
  pushed_state = false;
  if (site.state_stack &&
      (call == KernelCall::ForwardSaveScratch ||
       call == KernelCall::BackwardPop || call == KernelCall::BackwardRead)) {
    if (!f.state_stacks) [[unlikely]]
      throw std::logic_error("StanLIR: missing kernel state stacks");
    if (call == KernelCall::ForwardSaveScratch) {
      pushed_state = true;
      return f.state_stacks[site_idx].acquire_push_slot(site);
    }
    return f.state_stacks[site_idx].pop(call == KernelCall::BackwardRead);
  }
  return f.states ? f.states[site_idx] : nullptr;
}

inline void commit_kernel_state(IrFrame& f, uint32_t site_idx,
                                bool pushed_state) noexcept {
  if (pushed_state) f.state_stacks[site_idx].commit_push();
}

// A forward call's scratch: site.scratch_len doubles on the f64 tape,
// aligned to kScratchAlignment after `pad` doubles of padding, with room for
// the trailer that tape_commit_scratch writes. Null when len is 0.
inline double* tape_alloc_scratch(TapeArena& tape, int64_t len, int64_t& pad) {
  pad = 0;
  if (len <= 0) return nullptr;
  const int64_t start = tape.f64_top;
  pad = (kScratchAlignment - start % kScratchAlignment) % kScratchAlignment;
  tape.reserve_f64(start + pad + len + 1);
  return tape.f64 + start + pad;
}

// After the forward call: keeps the scratch on the tape with its padding as
// the trailer (`save`, a ForwardSaveScratch call), or drops it.
inline void tape_commit_scratch(TapeArena& tape, int64_t saved_top, int64_t len,
                                int64_t pad, bool save) {
  if (len <= 0) return;
  if (save) {
    tape.f64[saved_top + pad + len] = (double)pad;
    tape.f64_top = saved_top + pad + len + 1;
  } else {
    tape.f64_top = saved_top;
  }
}

// The scratch that a ForwardSaveScratch call left on the tape, popped from
// its top or, when `read`, from the read cursor (a multi-sweep backward).
inline double* tape_pop_scratch(TapeArena& tape, int64_t len, bool read) {
  int64_t& pos = read ? tape.f64_cursor : tape.f64_top;
  if (pos < len + 1) [[unlikely]]
    throw std::logic_error("StanLIR: scratch underflow");
  const int64_t pad = (int64_t)tape.f64[pos - 1];
  double* const scratch = tape.f64 + (pos - 1 - len);
  pos -= len + 1 + pad;
  return scratch;
}

// The backward of a density kernel (DensityBackwardPop / Read). The forward
// left the gradient of each argument in the scratch, and a zero in its last
// slot when there is none. each_arg(f) calls f(cell, scratch offset, length)
// for each argument that receives an adjoint; each gets seed * gradient
// added, or stored when `ow` (zeros when there is no gradient).
template <typename EachArg>
inline void density_bwd_apply(TapeArena& tape, int64_t len, bool read, bool ow,
                              const double* seed_cell, EachArg each_arg) {
  const double* const scratch = tape_pop_scratch(tape, len, read);
  if (scratch[len - 1] == 0.0) {
    if (ow)
      each_arg([](double* c, int64_t, int64_t n) { std::fill_n(c, n, 0.0); });
    return;
  }
  const double seed = seed_cell ? *seed_cell : 0.0;
  if (ow) {
    each_arg([&](double* c, int64_t off, int64_t n) {
      const double* const s = scratch + off;
      for (int64_t i = 0; i < n; ++i) c[i] = seed * s[i];
    });
  } else {
    each_arg([&](double* c, int64_t off, int64_t n) {
      const double* const s = scratch + off;
      for (int64_t i = 0; i < n; ++i) c[i] += seed * s[i];
    });
  }
}

// A kCompensated backward call: the cells that fold its adjoint terms, as
// offsets into the frame's adj array.
struct FoldCell {
  int64_t cell, comp, len;
};
inline constexpr int kMaxFoldCells = 8;

// The inputs (of the first n_in) that receive an adjoint and whose cell has
// a compensation, each compensation once. cell_of(k, out) fills `out` for
// input k and returns false when it has no compensation. Returns the count,
// or -1 when there are more than kMaxFoldCells.
template <typename CellOf>
inline int collect_fold_cells(uint8_t adjoint_mask, int n_in,
                              FoldCell (&out)[kMaxFoldCells], CellOf cell_of) {
  int n = 0;
  for (int k = 0; k < n_in; ++k) {
    if (((adjoint_mask >> k) & 1u) == 0) continue;
    FoldCell c;
    if (!cell_of(k, c)) continue;
    bool seen = false;
    for (int j = 0; j < n; ++j) seen = seen || out[j].comp == c.comp;
    if (seen) continue;
    if (n == kMaxFoldCells) return -1;
    out[n++] = c;
  }
  return n;
}

// Whether a compensated call with n_fold cells is the gather pullback that
// takes its one compensation as its scratch and folds into it itself.
inline bool kernel_fold_direct_eligible(const KernelSite& site, int n_fold) {
  return n_fold == 1 && site.opcode == OP_GATHER &&
         (site.variant == 5 || site.variant == 6) && site.scratch_len == 0 &&
         !site.may_throw && !site.dyn_lengths && !site.stateful &&
         !site.make_state;
}

// The other compensated calls: each cell takes the call's terms in a
// buffer of -0.0, gets its old value back, and then (when call() returns 0)
// the terms folded in, compensated into its comp. The buffer is local: the
// kernel may call back into the engine (an ODE or map_rect body), which
// needs one of its own.
template <typename Call>
inline int32_t run_kernel_fold_cells(double* adj, const FoldCell* cells, int n,
                                     Call call) {
  int64_t total = 0;
  for (int j = 0; j < n; ++j) total += cells[j].len;
  double small[64];
  std::unique_ptr<double[]> big;
  double* keep = small;
  if (total > 64) {
    big.reset(new double[(size_t)total]);
    keep = big.get();
  }
  for (int64_t j = 0, at = 0; j < n; at += cells[j].len, ++j) {
    double* cell = adj + cells[j].cell;
    std::copy_n(cell, cells[j].len, keep + at);
    std::fill_n(cell, cells[j].len, -0.0);
  }
  const int32_t rc = call();
  for (int64_t j = 0, at = 0; j < n; at += cells[j].len, ++j) {
    double* cell = adj + cells[j].cell;
    double* comp = adj + cells[j].comp;
    for (int64_t i = 0; i < cells[j].len; ++i) {
      const double term = cell[i];
      cell[i] = keep[at + i];
      if (rc == 0) fold_add(cell[i], term, comp[i]);
    }
  }
  return rc;
}

}  // namespace ir
}  // namespace stanli

#endif
