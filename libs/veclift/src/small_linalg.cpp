// Register-resident (n = 1..4) and stack-scratch (n = 5..16) veclift-JIT
// small-matrix linear algebra micro-kernels.
//
// Zero external dependencies, zero heap scratch,
// zero std::call_once / mutexes / thread_local destructors.
#include "veclift/blas.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(__EMSCRIPTEN__) && !defined(__wasm__) &&                     \
    ((defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
      defined(_M_X64)))
#define VECLIFT_SMALL_LINALG_BACKEND 1
#include "veclift/cache.hpp"
#include "veclift/codegen.hpp"
#include "veclift/exec.hpp"
#include "veclift/ir.hpp"
#include "veclift/target.hpp"
#endif

namespace veclift {
namespace blas {
namespace small {

namespace {

#ifdef VECLIFT_SMALL_LINALG_BACKEND

constexpr double kNegLogSqrtTwoPi = -0.91893853320467274178032973640562;
constexpr double kScaleHi = 1e150;
constexpr double kScaleLo = 1e-150;

namespace mj = ::veclift;

// ---- ABI function pointer types -------------------------------------------

using PotrfSmallFn = int (*)(const double* a, double* l, double sym_tol);
using SpdSolveSmallFwdFn = int (*)(int64_t k, const double* a, const double* b,
                                   double* x, double sym_tol);
using SpdSolveSmallBwdFn = int (*)(int64_t k, const double* a, const double* x,
                                   const double* g, double* adj_a,
                                   double* adj_b, int32_t flags);
using QrSolveSmallFwdFn = int (*)(int64_t k, const double* a, const double* b,
                                  double* x, double* qr_out, double* tau_out);
using QrSolveSmallBwdFn = int (*)(int64_t k, const double* a, const double* x,
                                  const double* g, const double* qr_in,
                                  const double* tau_in, double* adj_a,
                                  double* adj_b, int32_t flags);
using MncSmallFwdFn = int (*)(const double* y, const double* mu,
                              const double* l, double* scratch,
                              double* out_quad, int32_t flags);

struct GenPotrfArgs {
  int64_t n;
  const double* a;
  int64_t lda;
  double* l;
  int64_t ldl;
  double sym_tol;
};
using PotrfGenFn = int (*)(const GenPotrfArgs*);

struct GenCholBwdArgs {
  int64_t n;
  const double* l;
  int64_t ldl;
  const double* out_adj;
  int64_t ld_out;
  double* in_adj;
  int64_t ld_in;
};
using CholBwdGenFn = int (*)(const GenCholBwdArgs*);

struct GenSpdFwdArgs {
  int64_t n;
  int64_t k;
  const double* a;
  int64_t lda;
  const double* b;
  int64_t ldb;
  double* x;
  int64_t ldx;
  double sym_tol;
};
using SpdFwdGenFn = int (*)(const GenSpdFwdArgs*);

struct GenSpdBwdArgs {
  int64_t n;
  int64_t k;
  const double* a;
  int64_t lda;
  const double* x;
  int64_t ldx;
  const double* g;
  int64_t ldg;
  double* adj_a;
  int64_t ld_aa;
  double* adj_b;
  int64_t ld_ab;
  int32_t flags;
};
using SpdBwdGenFn = int (*)(const GenSpdBwdArgs*);

struct GenTrsmArgs {
  int64_t n;
  int64_t k;
  int32_t flags;  // bit0=left, bit1=lower, bit2=trans, bit3=unit
  const double* a;
  int64_t lda;
  double* b;
  int64_t ldb;
};
using TrsmGenFn = int (*)(const GenTrsmArgs*);

struct GenGeqrfArgs {
  int64_t m;
  int64_t n;
  double* a;
  int64_t lda;
  double* tau;
};
using GeqrfGenFn = int (*)(const GenGeqrfArgs*);

struct GenOrgqrArgs {
  int64_t m;
  int64_t n;
  double* a;
  int64_t lda;
  const double* tau;
};
using OrgqrGenFn = int (*)(const GenOrgqrArgs*);

struct GenQrFwdArgs {
  int64_t n;
  int64_t k;
  const double* a;
  int64_t lda;
  const double* b;
  int64_t ldb;
  double* x;
  int64_t ldx;
  double* qr_out;
  double* tau_out;
};
using QrFwdGenFn = int (*)(const GenQrFwdArgs*);

struct GenQrBwdArgs {
  int64_t n;
  int64_t k;
  const double* a;
  int64_t lda;
  const double* x;
  int64_t ldx;
  const double* g;
  int64_t ldg;
  const double* qr_in;
  const double* tau_in;
  double* adj_a;
  int64_t ld_aa;
  double* adj_b;
  int64_t ld_ab;
  int32_t flags;
};
using QrBwdGenFn = int (*)(const GenQrBwdArgs*);

struct GenMncArgs {
  int64_t n;
  const double* y;
  const double* mu;
  const double* l;
  double* scratch;
  double* out_quad;
  int32_t flags;  // bits 0..2 = mask, bit 3 = record
};
using MncGenFn = int (*)(const GenMncArgs*);

struct SmallKernels {
  std::vector<mj::OwnedExecMem> mems;

  SmallKernels() = default;
  SmallKernels(const SmallKernels&) = delete;
  SmallKernels& operator=(const SmallKernels&) = delete;

  PotrfSmallFn potrf[5] = {};
  SpdSolveSmallFwdFn spd_l_fwd[5] = {};
  SpdSolveSmallFwdFn spd_r_fwd[5] = {};
  SpdSolveSmallBwdFn spd_l_bwd[5] = {};
  SpdSolveSmallBwdFn spd_r_bwd[5] = {};
  QrSolveSmallFwdFn qr_fwd[5] = {};
  QrSolveSmallBwdFn qr_bwd[5] = {};
  MncSmallFwdFn mnc_fwd[5] = {};

  PotrfGenFn potrf_gen = nullptr;
  CholBwdGenFn chol_bwd_gen = nullptr;
  SpdFwdGenFn spd_l_fwd_gen = nullptr;
  SpdFwdGenFn spd_r_fwd_gen = nullptr;
  SpdBwdGenFn spd_l_bwd_gen = nullptr;
  SpdBwdGenFn spd_r_bwd_gen = nullptr;
  TrsmGenFn trsm_gen = nullptr;
  GeqrfGenFn geqrf_gen = nullptr;
  OrgqrGenFn orgqr_gen = nullptr;
  QrFwdGenFn qr_fwd_gen = nullptr;
  QrBwdGenFn qr_bwd_gen = nullptr;
  MncGenFn mnc_fwd_gen = nullptr;

  Info info{};
};

mj::OnceCache<SmallKernels> g_cache;

// Hot path uses veclift::epoch_now() (single atomic load, zero syscall).

// ---- IR helpers -----------------------------------------------------------

inline mj::Value ir_ptr_off(mj::Builder& b, mj::Value base, mj::Value idx) {
  return b.add(base, b.shl(idx, b.ci64(3)));
}

inline mj::Value ir_load_d(mj::Builder& b, mj::Value base, mj::Value idx,
                           mj::MemTag tag = {}) {
  return b.load_idx(mj::Type::F64, base, idx, 3, tag);
}

inline void ir_store_d(mj::Builder& b, mj::Value val, mj::Value base,
                       mj::Value idx, mj::MemTag tag = {}) {
  b.store_idx(val, base, idx, 3, tag);
}

inline mj::Value ir_is_not_finite(mj::Builder& b, mj::Value x) {
  return b.cmp(mj::Cond::Ne, b.sub(x, x), b.cf64(0.0));
}

inline mj::Value ir_is_not_pos_finite(mj::Builder& b, mj::Value x) {
  return b.bor(ir_is_not_finite(b, x), b.cmp(mj::Cond::Le, x, b.cf64(0.0)));
}

inline mj::Value ir_is_not_sym(mj::Builder& b, mj::Value a_ij, mj::Value a_ji,
                               mj::Value sym_tol) {
  // !(fabs(a_ij - a_ji) <= sym_tol): catches asymmetry, NaN, and Inf.
  return b.bxor(b.cmp(mj::Cond::Le, b.abs(b.sub(a_ij, a_ji)), sym_tol),
                b.ci32(1));
}

inline mj::Value ir_is_bad_scale(mj::Builder& b, mj::Value max_abs) {
  // Trap when non-finite or outside [kScaleLo, kScaleHi] (unless exact 0).
  const mj::Value not_fin = ir_is_not_finite(b, max_abs);
  const mj::Value too_hi = b.cmp(mj::Cond::Gt, max_abs, b.cf64(kScaleHi));
  const mj::Value nz = b.cmp(mj::Cond::Gt, max_abs, b.cf64(0.0));
  const mj::Value too_lo =
      b.band(nz, b.cmp(mj::Cond::Lt, max_abs, b.cf64(kScaleLo)));
  return b.bor(not_fin, b.bor(too_hi, too_lo));
}

inline mj::Value ir_max2(mj::Builder& b, mj::Value a, mj::Value c) {
  return b.select(b.cmp(mj::Cond::Ge, a, c), a, c);
}

inline mj::Value ir_idx2d(mj::Builder& b, mj::Value r, mj::Value c,
                          mj::Value ld) {
  return b.add(r, b.mul(c, ld));
}

// Emits a simple counted loop: for (int64_t i = start; i < end; ++i) body(i)
template <typename Body>
void ir_for(mj::Builder& b, mj::Value start, mj::Value end, Body&& body) {
  const mj::Block hdr = b.block({mj::Type::I64});
  const mj::Block lbody = b.block({});
  const mj::Block after = b.block({});
  b.br(hdr, {start});

  b.set_block(hdr);
  const mj::Value i = b.param(hdr, 0);
  const mj::Value cond = b.cmp(mj::Cond::Lt, i, end);
  b.br_cond(cond, lbody, {}, after, {});

  b.set_block(lbody);
  body(i);
  b.br(hdr, {b.add(i, b.ci64(1))});

  b.set_block(after);
}

// Emits a simple reverse counted loop: for (int64_t i = end - 1; i >= start;
// --i) body(i)
template <typename Body>
void ir_for_rev(mj::Builder& b, mj::Value start, mj::Value end, Body&& body) {
  const mj::Block hdr = b.block({mj::Type::I64});
  const mj::Block lbody = b.block({});
  const mj::Block after = b.block({});
  b.br(hdr, {b.sub(end, b.ci64(1))});

  b.set_block(hdr);
  const mj::Value i = b.param(hdr, 0);
  const mj::Value cond = b.cmp(mj::Cond::Ge, i, start);
  b.br_cond(cond, lbody, {}, after, {});

  b.set_block(lbody);
  body(i);
  b.br(hdr, {b.sub(i, b.ci64(1))});

  b.set_block(after);
}

// Emits a counted reduction keeping the accumulator strictly in a register:
//   T acc = init; for (int64_t i = start; i < end; ++i) acc = body(i, acc);
//   return acc;
template <typename Body>
mj::Value ir_fold(mj::Builder& b, mj::Value start, mj::Value end,
                  mj::Value init, Body&& body) {
  const mj::Type t = b.type(init);
  const mj::Block hdr = b.block({mj::Type::I64, t});
  const mj::Block lbody = b.block({});
  const mj::Block after = b.block({});
  b.br(hdr, {start, init});

  b.set_block(hdr);
  const mj::Value i = b.param(hdr, 0);
  const mj::Value acc = b.param(hdr, 1);
  b.br_cond(b.cmp(mj::Cond::Lt, i, end), lbody, {}, after, {});

  b.set_block(lbody);
  const mj::Value next_acc = body(i, acc);
  b.br(hdr, {b.add(i, b.ci64(1)), next_acc});

  b.set_block(after);
  return acc;
}

// Emits an if (cond) then_body(); (no else value)
template <typename Then>
void ir_if(mj::Builder& b, mj::Value cond, Then&& then_body) {
  const mj::Block t = b.block({});
  const mj::Block m = b.block({});
  b.br_cond(cond, t, {}, m, {});
  b.set_block(t);
  then_body();
  b.br(m, {});
  b.set_block(m);
}

// Emits an if (cond) then_body(); else else_body();
template <typename Then, typename Else>
void ir_if_else(mj::Builder& b, mj::Value cond, Then&& then_body,
                Else&& else_body) {
  const mj::Block t = b.block({});
  const mj::Block f = b.block({});
  const mj::Block m = b.block({});
  b.br_cond(cond, t, {}, f, {});
  b.set_block(t);
  then_body();
  b.br(m, {});
  b.set_block(f);
  else_body();
  b.br(m, {});
  b.set_block(m);
}

// ---- Register-resident Cholesky factorization helper (n = 1..4) -----------
// Returns lower triangle L[r + c * n] (r >= c) in SSA Values.
// Traps with return code 1 on non-symmetric, non-finite, or non-PD matrix.
void emit_potrf_regs(mj::Builder& b, int n, mj::Value a_ptr, bool check_sym,
                     mj::Value sym_tol, mj::Value L[4][4]) {
  // Alias 0 allows a_ptr == l_ptr safely in callers that overwrite in place.
  const mj::MemTag tag_a{/*alias=*/0, /*readonly=*/false, /*movable=*/false};
  mj::Value A[4][4];
  for (int c = 0; c < n; ++c) {
    for (int r = 0; r < n; ++r) {
      if (r >= c || check_sym) {
        A[r][c] = b.load(mj::Type::F64, a_ptr, (r + c * n) * 8, tag_a);
      }
    }
  }
  if (check_sym) {
    for (int c = 0; c < n; ++c) {
      for (int r = c + 1; r < n; ++r) {
        b.trap_if(ir_is_not_sym(b, A[r][c], A[c][r], sym_tol), 1);
      }
    }
  }
  for (int j = 0; j < n; ++j) {
    b.trap_if(ir_is_not_finite(b, A[j][j]), 1);
    mj::Value s = A[j][j];
    for (int k = 0; k < j; ++k) {
      s = b.sub(s, b.mul(L[j][k], L[j][k]));
    }
    b.trap_if(ir_is_not_pos_finite(b, s), 1);
    // Reject severe diagonal cancellation (s <= 1e-4 * A_jj) so LAPACK handles
    // ill-conditioned matrices where subtraction order dominates accuracy.
    b.trap_if(
        b.bxor(b.cmp(mj::Cond::Gt, s, b.mul(b.cf64(1e-4), A[j][j])), b.ci32(1)),
        1);
    const mj::Value ljj = b.sqrt(s);
    b.trap_if(ir_is_not_pos_finite(b, ljj), 1);
    L[j][j] = ljj;
    for (int i = j + 1; i < n; ++i) {
      b.trap_if(ir_is_not_finite(b, A[i][j]), 1);
      mj::Value t = A[i][j];
      for (int k = 0; k < j; ++k) {
        t = b.sub(t, b.mul(L[i][k], L[j][k]));
      }
      L[i][j] = b.div(t, ljj);
    }
  }
}

// Forward substitution L * y = rhs in registers (n = 1..4)
void emit_fwd_sub_regs(mj::Builder& b, int n, mj::Value L[4][4],
                       const mj::Value rhs[4], mj::Value y[4]) {
  for (int i = 0; i < n; ++i) {
    mj::Value s = rhs[i];
    for (int k = 0; k < i; ++k) {
      s = b.sub(s, b.mul(L[i][k], y[k]));
    }
    y[i] = b.div(s, L[i][i]);
  }
}

// Back substitution L^T * x = y in registers (n = 1..4)
void emit_bwd_sub_lt_regs(mj::Builder& b, int n, mj::Value L[4][4],
                          const mj::Value y[4], mj::Value x[4]) {
  for (int i = n - 1; i >= 0; --i) {
    mj::Value s = y[i];
    for (int k = i + 1; k < n; ++k) {
      s = b.sub(s, b.mul(L[k][i], x[k]));
    }
    x[i] = b.div(s, L[i][i]);
  }
}

// SIMD vectorized forward/back substitution for right solve X * L * L^T = B
void emit_spd_right_vec_regs(mj::Builder& b, int n, mj::Value Lv[4][4],
                             const mj::Value bv[4], mj::Value xv[4]) {
  mj::Value yv[4];
  for (int i = 0; i < n; ++i) {
    mj::Value s = bv[i];
    for (int k = 0; k < i; ++k) {
      s = b.sub(s, b.mul(yv[k], Lv[i][k]));
    }
    yv[i] = b.div(s, Lv[i][i]);
  }
  for (int i = n - 1; i >= 0; --i) {
    mj::Value s = yv[i];
    for (int k = i + 1; k < n; ++k) {
      s = b.sub(s, b.mul(xv[k], Lv[k][i]));
    }
    xv[i] = b.div(s, Lv[i][i]);
  }
}

// ---- Specialized builders (n = 1..4) --------------------------------------

bool compile_fn(mj::Function& fn, const mj::Target& target, mj::Code& code,
                std::string* err) {
  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

bool build_potrf_small(const mj::Target& target, int n, mj::Code& code,
                       std::string* err) {
  mj::Function fn;
  const mj::Sig sig{
      mj::Type::I32, {mj::Type::I64, mj::Type::I64, mj::Type::F64}, 0b011};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value a_ptr = b.arg(0);
  const mj::Value l_ptr = b.arg(1);
  const mj::Value sym_tol = b.arg(2);
  mj::Value L[4][4];
  emit_potrf_regs(b, n, a_ptr, /*check_sym=*/true, sym_tol, L);
  mj::Value max_l = L[0][0], min_l = L[0][0];
  for (int j = 1; j < n; ++j) {
    max_l = ir_max2(b, max_l, L[j][j]);
    min_l = b.select(b.cmp(mj::Cond::Le, L[j][j], min_l), L[j][j], min_l);
  }
  b.trap_if(b.cmp(mj::Cond::Le, min_l, b.mul(b.cf64(1e-2), max_l)), 1);
  const mj::Value zero = b.cf64(0.0);
  for (int c = 0; c < n; ++c) {
    for (int r = 0; r < n; ++r) {
      const mj::Value v = (r >= c) ? L[r][c] : zero;
      b.store(v, l_ptr, (r + c * n) * 8);
    }
  }
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_solve_left_fwd_small(const mj::Target& target, int n,
                                    mj::Code& code, std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::F64},
                    0b01110};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value k = b.arg(0);
  const mj::Value a_ptr = b.arg(1);
  const mj::Value b_ptr = b.arg(2);
  const mj::Value x_ptr = b.arg(3);
  const mj::Value sym_tol = b.arg(4);
  mj::Value L[4][4];
  emit_potrf_regs(b, n, a_ptr, /*check_sym=*/true, sym_tol, L);

  const mj::Value n_v = b.ci64(n);
  ir_for(b, b.ci64(0), k, [&](mj::Value j) {
    const mj::Value off = b.mul(j, n_v);
    mj::Value bv[4], yv[4], xv[4];
    for (int r = 0; r < n; ++r) {
      bv[r] = ir_load_d(b, b_ptr, b.add(off, b.ci64(r)));
    }
    emit_fwd_sub_regs(b, n, L, bv, yv);
    emit_bwd_sub_lt_regs(b, n, L, yv, xv);
    for (int r = 0; r < n; ++r) {
      ir_store_d(b, xv[r], x_ptr, b.add(off, b.ci64(r)));
    }
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_solve_right_fwd_small(const mj::Target& target, int n,
                                     mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::F64},
                    0b01110};
  mj::Builder b(fn, lanes, sig);
  const mj::Value k = b.arg(0);
  const mj::Value a_ptr = b.arg(1);
  const mj::Value b_ptr = b.arg(2);
  const mj::Value x_ptr = b.arg(3);
  const mj::Value sym_tol = b.arg(4);
  mj::Value L[4][4];
  emit_potrf_regs(b, n, a_ptr, /*check_sym=*/true, sym_tol, L);

  const mj::Value lanes_v = b.ci64(lanes);
  const mj::Block vec_hdr = b.block({mj::Type::I64});
  const mj::Block vec_body = b.block({});
  const mj::Block tail_pre = b.block({mj::Type::I64});
  const mj::Block tail_hdr = b.block({mj::Type::I64});
  const mj::Block tail_body = b.block({});
  const mj::Block done = b.block({});

  mj::Value Lv[4][4];
  const mj::Value k_ge_lanes = b.cmp(mj::Cond::Ge, k, lanes_v);
  b.br_cond(k_ge_lanes, vec_hdr, {b.ci64(0)}, tail_pre, {b.ci64(0)});

  b.set_block(vec_hdr);
  const mj::Value rv = b.param(vec_hdr, 0);
  const mj::Value vcond = b.cmp(mj::Cond::Le, b.add(rv, lanes_v), k);
  b.br_cond(vcond, vec_body, {}, tail_pre, {rv});

  b.set_block(vec_body);
  for (int c = 0; c < n; ++c) {
    for (int r = c; r < n; ++r) {
      Lv[r][c] = b.splat(L[r][c]);
    }
  }
  mj::Value bv[4], xv[4];
  for (int c = 0; c < n; ++c) {
    const mj::Value col_off = b.add(rv, b.mul(b.ci64(c), k));
    bv[c] = b.load_idx(mj::Type::F64V, b_ptr, col_off, 3);
  }
  emit_spd_right_vec_regs(b, n, Lv, bv, xv);
  for (int c = 0; c < n; ++c) {
    const mj::Value col_off = b.add(rv, b.mul(b.ci64(c), k));
    b.store_idx(xv[c], x_ptr, col_off, 3);
  }
  b.br(vec_hdr, {b.add(rv, lanes_v)});

  b.set_block(tail_pre);
  const mj::Value r0 = b.param(tail_pre, 0);
  b.br(tail_hdr, {r0});

  b.set_block(tail_hdr);
  const mj::Value rs = b.param(tail_hdr, 0);
  const mj::Value scond = b.cmp(mj::Cond::Lt, rs, k);
  b.br_cond(scond, tail_body, {}, done, {});

  b.set_block(tail_body);
  mj::Value bs[4], ys[4], xs[4];
  for (int c = 0; c < n; ++c) {
    bs[c] = ir_load_d(b, b_ptr, b.add(rs, b.mul(b.ci64(c), k)));
  }
  emit_fwd_sub_regs(b, n, L, bs, ys);
  emit_bwd_sub_lt_regs(b, n, L, ys, xs);
  for (int c = 0; c < n; ++c) {
    ir_store_d(b, xs[c], x_ptr, b.add(rs, b.mul(b.ci64(c), k)));
  }
  b.br(tail_hdr, {b.add(rs, b.ci64(1))});

  b.set_block(done);
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_solve_left_bwd_small(const mj::Target& target, int n,
                                    mj::Code& code, std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I32},
                    0b0111110};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value k = b.arg(0);
  const mj::Value a_ptr = b.arg(1);
  const mj::Value x_ptr = b.arg(2);
  const mj::Value g_ptr = b.arg(3);
  const mj::Value aa_ptr = b.arg(4);
  const mj::Value ab_ptr = b.arg(5);
  const mj::Value flags = b.arg(6);
  const mj::Value div_var = b.band(flags, b.ci32(1));
  const mj::Value dvd_var = b.band(flags, b.ci32(2));

  mj::Value L[4][4];
  emit_potrf_regs(b, n, a_ptr, /*check_sym=*/false, b.cf64(0.0), L);

  const mj::Value n_v = b.ci64(n);
  ir_if_else(
      b, dvd_var,
      [&]() {
        // Solve A * Y = G column by column; accumulate adj_b += Y and
        // adj_a -= Y * X^T.
        const mj::Value rhs_buf = b.alloca_(static_cast<uint32_t>(n * n * 8));
        const mj::MemTag tag_s{/*alias=*/15, false, false};
        for (int p = 0; p < n * n; ++p)
          b.store(b.cf64(0.0), rhs_buf, p * 8, tag_s);
        ir_for(b, b.ci64(0), k, [&](mj::Value j) {
          const mj::Value off = b.mul(j, n_v);
          mj::Value gv[4], zv[4], yv[4];
          for (int r = 0; r < n; ++r)
            gv[r] = ir_load_d(b, g_ptr, b.add(off, b.ci64(r)));
          emit_fwd_sub_regs(b, n, L, gv, zv);
          emit_bwd_sub_lt_regs(b, n, L, zv, yv);
          for (int r = 0; r < n; ++r) {
            const mj::Value cur = ir_load_d(b, ab_ptr, b.add(off, b.ci64(r)));
            ir_store_d(b, b.add(cur, yv[r]), ab_ptr, b.add(off, b.ci64(r)));
          }
          ir_if(b, div_var, [&]() {
            mj::Value xv[4];
            for (int c = 0; c < n; ++c)
              xv[c] = ir_load_d(b, x_ptr, b.add(off, b.ci64(c)));
            for (int c = 0; c < n; ++c) {
              for (int r = 0; r < n; ++r) {
                const int p = r + c * n;
                const mj::Value cur =
                    b.load(mj::Type::F64, rhs_buf, p * 8, tag_s);
                b.store(b.add(cur, b.mul(yv[r], xv[c])), rhs_buf, p * 8, tag_s);
              }
            }
          });
        });
        ir_if(b, div_var, [&]() {
          for (int p = 0; p < n * n; ++p) {
            const mj::Value acc = b.load(mj::Type::F64, rhs_buf, p * 8, tag_s);
            const mj::Value cur = b.load(mj::Type::F64, aa_ptr, p * 8);
            b.store(b.sub(cur, acc), aa_ptr, p * 8);
          }
        });
      },
      [&]() {
        // Divisor-only: RHS = G * X^T (n x n), solve A * W = RHS, adj_a -= W.
        ir_if(b, div_var, [&]() {
          const mj::Value rhs_buf = b.alloca_(static_cast<uint32_t>(n * n * 8));
          const mj::MemTag tag_s{/*alias=*/15, false, false};
          for (int p = 0; p < n * n; ++p)
            b.store(b.cf64(0.0), rhs_buf, p * 8, tag_s);
          ir_for(b, b.ci64(0), k, [&](mj::Value j) {
            const mj::Value off = b.mul(j, n_v);
            mj::Value gv[4], xv[4];
            for (int r = 0; r < n; ++r) {
              gv[r] = ir_load_d(b, g_ptr, b.add(off, b.ci64(r)));
              xv[r] = ir_load_d(b, x_ptr, b.add(off, b.ci64(r)));
            }
            for (int c = 0; c < n; ++c) {
              for (int r = 0; r < n; ++r) {
                const int p = r + c * n;
                const mj::Value cur =
                    b.load(mj::Type::F64, rhs_buf, p * 8, tag_s);
                b.store(b.add(cur, b.mul(gv[r], xv[c])), rhs_buf, p * 8, tag_s);
              }
            }
          });
          for (int c = 0; c < n; ++c) {
            mj::Value rv[4], zv[4], wv[4];
            for (int r = 0; r < n; ++r)
              rv[r] = b.load(mj::Type::F64, rhs_buf, (r + c * n) * 8, tag_s);
            emit_fwd_sub_regs(b, n, L, rv, zv);
            emit_bwd_sub_lt_regs(b, n, L, zv, wv);
            for (int r = 0; r < n; ++r) {
              const int p = r + c * n;
              const mj::Value cur = b.load(mj::Type::F64, aa_ptr, p * 8);
              b.store(b.sub(cur, wv[r]), aa_ptr, p * 8);
            }
          }
        });
      });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_solve_right_bwd_small(const mj::Target& target, int n,
                                     mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I32},
                    0b0111110};
  mj::Builder b(fn, lanes, sig);
  const mj::Value k = b.arg(0);
  const mj::Value a_ptr = b.arg(1);
  const mj::Value x_ptr = b.arg(2);
  const mj::Value g_ptr = b.arg(3);
  const mj::Value aa_ptr = b.arg(4);
  const mj::Value ab_ptr = b.arg(5);
  const mj::Value flags = b.arg(6);
  const mj::Value div_var = b.band(flags, b.ci32(1));
  const mj::Value dvd_var = b.band(flags, b.ci32(2));

  mj::Value L[4][4];
  emit_potrf_regs(b, n, a_ptr, /*check_sym=*/false, b.cf64(0.0), L);
  const mj::MemTag tag_s{/*alias=*/15, false, false};

  ir_if_else(
      b, dvd_var,
      [&]() {
        // Solve Y * A = G directly on rows (no transpose!).
        // adj_b += Y, and if div_var: adj_a -= Y^T * X.
        const mj::Value acc_buf = b.alloca_(static_cast<uint32_t>(n * n * 8));
        for (int p = 0; p < n * n; ++p)
          b.store(b.cf64(0.0), acc_buf, p * 8, tag_s);
        ir_for(b, b.ci64(0), k, [&](mj::Value r) {
          mj::Value gs[4], zs[4], ys[4];
          for (int c = 0; c < n; ++c)
            gs[c] = ir_load_d(b, g_ptr, b.add(r, b.mul(b.ci64(c), k)));
          emit_fwd_sub_regs(b, n, L, gs, zs);
          emit_bwd_sub_lt_regs(b, n, L, zs, ys);
          for (int c = 0; c < n; ++c) {
            const mj::Value idx = b.add(r, b.mul(b.ci64(c), k));
            const mj::Value cur = ir_load_d(b, ab_ptr, idx);
            ir_store_d(b, b.add(cur, ys[c]), ab_ptr, idx);
          }
          ir_if(b, div_var, [&]() {
            mj::Value xs[4];
            for (int c = 0; c < n; ++c)
              xs[c] = ir_load_d(b, x_ptr, b.add(r, b.mul(b.ci64(c), k)));
            for (int c = 0; c < n; ++c) {
              for (int i = 0; i < n; ++i) {
                const int p = i + c * n;
                const mj::Value cur =
                    b.load(mj::Type::F64, acc_buf, p * 8, tag_s);
                b.store(b.add(cur, b.mul(ys[i], xs[c])), acc_buf, p * 8, tag_s);
              }
            }
          });
        });
        ir_if(b, div_var, [&]() {
          for (int p = 0; p < n * n; ++p) {
            const mj::Value acc = b.load(mj::Type::F64, acc_buf, p * 8, tag_s);
            const mj::Value cur = b.load(mj::Type::F64, aa_ptr, p * 8);
            b.store(b.sub(cur, acc), aa_ptr, p * 8);
          }
        });
      },
      [&]() {
        // Divisor-only: RHS = G^T * X (n x n), solve W * A = RHS, adj_a -= W.
        ir_if(b, div_var, [&]() {
          const mj::Value rhs_buf = b.alloca_(static_cast<uint32_t>(n * n * 8));
          for (int p = 0; p < n * n; ++p)
            b.store(b.cf64(0.0), rhs_buf, p * 8, tag_s);
          ir_for(b, b.ci64(0), k, [&](mj::Value r) {
            mj::Value gs[4], xs[4];
            for (int c = 0; c < n; ++c) {
              gs[c] = ir_load_d(b, g_ptr, b.add(r, b.mul(b.ci64(c), k)));
              xs[c] = ir_load_d(b, x_ptr, b.add(r, b.mul(b.ci64(c), k)));
            }
            for (int c = 0; c < n; ++c) {
              for (int i = 0; i < n; ++i) {
                const int p = i + c * n;
                const mj::Value cur =
                    b.load(mj::Type::F64, rhs_buf, p * 8, tag_s);
                b.store(b.add(cur, b.mul(gs[i], xs[c])), rhs_buf, p * 8, tag_s);
              }
            }
          });
          // Solve col c of A * W = RHS where RHS(r, c) = (G^T * X)(r, c).
          for (int c = 0; c < n; ++c) {
            mj::Value rs[4], zs[4], ws[4];
            for (int r = 0; r < n; ++r)
              rs[r] = b.load(mj::Type::F64, rhs_buf, (r + c * n) * 8, tag_s);
            emit_fwd_sub_regs(b, n, L, rs, zs);
            emit_bwd_sub_lt_regs(b, n, L, zs, ws);
            for (int r = 0; r < n; ++r) {
              const int p = r + c * n;
              const mj::Value cur = b.load(mj::Type::F64, aa_ptr, p * 8);
              b.store(b.sub(cur, ws[r]), aa_ptr, p * 8);
            }
          }
        });
      });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

// Straight-line register-resident Householder QR factorization for n = 1..4.
// Exact LAPACK/LAPACK compact representation:
//   H_j = I - tau[j] * v_j * v_j^T, v_j[j] = 1, v_j[j+1..n-1] = QR[j+1..n-1, j]
void emit_qr_regs(mj::Builder& b, int n, mj::Value A[4][4], mj::Value tau[4]) {
  for (int j = 0; j < n; ++j) {
    if (j == n - 1) {
      tau[j] = b.cf64(0.0);
      b.trap_if(ir_is_not_finite(b, A[j][j]), 1);
      b.trap_if(b.cmp(mj::Cond::Eq, A[j][j], b.cf64(0.0)), 1);
      continue;
    }
    mj::Value max_abs = b.abs(A[j][j]);
    for (int i = j + 1; i < n; ++i) {
      max_abs = ir_max2(b, max_abs, b.abs(A[i][j]));
    }
    b.trap_if(ir_is_bad_scale(b, max_abs), 1);

    mj::Value tail_sq = b.cf64(0.0);
    for (int i = j + 1; i < n; ++i) {
      tail_sq = b.add(tail_sq, b.mul(A[i][j], A[i][j]));
    }
    const mj::Value x0 = A[j][j];
    const mj::Value tail_zero = b.cmp(mj::Cond::Eq, tail_sq, b.cf64(0.0));
    const mj::Value norm = b.sqrt(b.add(b.mul(x0, x0), tail_sq));
    const mj::Value beta =
        b.select(b.cmp(mj::Cond::Ge, x0, b.cf64(0.0)), b.neg(norm), norm);
    const mj::Value v0 = b.sub(x0, beta);
    const mj::Value tau_j =
        b.select(tail_zero, b.cf64(0.0), b.div(b.sub(beta, x0), beta));
    const mj::Value rjj = b.select(tail_zero, x0, beta);
    b.trap_if(ir_is_not_finite(b, rjj), 1);
    b.trap_if(b.cmp(mj::Cond::Eq, rjj, b.cf64(0.0)), 1);

    mj::Value vtail[4];
    for (int i = j + 1; i < n; ++i) {
      vtail[i] = b.select(tail_zero, b.cf64(0.0), b.div(A[i][j], v0));
      A[i][j] = vtail[i];
    }
    A[j][j] = rjj;
    tau[j] = tau_j;

    // Apply H_j from the left to trailing columns c = j+1..n-1.
    for (int c = j + 1; c < n; ++c) {
      mj::Value dot = A[j][c];
      for (int i = j + 1; i < n; ++i) {
        dot = b.add(dot, b.mul(vtail[i], A[i][c]));
      }
      const mj::Value s = b.mul(tau_j, dot);
      A[j][c] = b.sub(A[j][c], s);
      for (int i = j + 1; i < n; ++i) {
        A[i][c] = b.sub(A[i][c], b.mul(s, vtail[i]));
      }
    }
  }
}

bool build_qr_solve_fwd_small(const mj::Target& target, int n, mj::Code& code,
                              std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64},
                    0b111110};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value k = b.arg(0);
  const mj::Value a_ptr = b.arg(1);
  const mj::Value b_ptr = b.arg(2);
  const mj::Value x_ptr = b.arg(3);
  const mj::Value qr_out = b.arg(4);
  const mj::Value tau_out = b.arg(5);

  mj::Value A[4][4], tau[4];
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < n; ++r)
      A[r][c] = b.load(mj::Type::F64, a_ptr, (r + c * n) * 8);

  emit_qr_regs(b, n, A, tau);

  // Fall back to LAPACK on ill-conditioned R (min |r_ii| <= 1e-4 * max |r_ii|)
  // so ill-conditioned solves (e.g. Hilbert matrices) retain LAPACK exact
  // rounding and accuracy contract.
  mj::Value max_r = b.abs(A[0][0]);
  mj::Value min_r = max_r;
  for (int j = 1; j < n; ++j) {
    const mj::Value ar = b.abs(A[j][j]);
    max_r = ir_max2(b, max_r, ar);
    min_r = b.select(b.cmp(mj::Cond::Le, ar, min_r), ar, min_r);
  }
  b.trap_if(b.cmp(mj::Cond::Le, min_r, b.mul(b.cf64(1e-4), max_r)), 1);

  const mj::Value has_qr = b.cmp(mj::Cond::Ne, qr_out, b.ci64(0));
  const mj::Value has_tau = b.cmp(mj::Cond::Ne, tau_out, b.ci64(0));
  ir_if(b, b.band(has_qr, has_tau), [&]() {
    for (int c = 0; c < n; ++c)
      for (int r = 0; r < n; ++r) b.store(A[r][c], qr_out, (r + c * n) * 8);
    for (int j = 0; j < n; ++j) b.store(tau[j], tau_out, j * 8);
  });

  const mj::Value n_v = b.ci64(n);
  ir_for(b, b.ci64(0), k, [&](mj::Value col) {
    const mj::Value off = b.mul(col, n_v);
    mj::Value w[4];
    for (int r = 0; r < n; ++r)
      w[r] = ir_load_d(b, b_ptr, b.add(off, b.ci64(r)));
    // Apply Q^T = H_{n-2} ... H_0, skipping identity reflectors (tau == 0)
    // so zero * Inf cannot turn finite entries into NaN.
    for (int j = 0; j < n - 1; ++j) {
      const mj::Value nz = b.cmp(mj::Cond::Ne, tau[j], b.cf64(0.0));
      std::vector<mj::Value> old_w, new_w;
      std::vector<mj::Type> w_types;
      for (int i = j; i < n; ++i) {
        old_w.push_back(w[i]);
        w_types.push_back(mj::Type::F64);
      }
      const mj::Block apply = b.block({});
      const mj::Block merge = b.block(w_types);
      b.br_cond(nz, apply, {}, merge, old_w);
      b.set_block(apply);
      mj::Value dot = w[j];
      for (int i = j + 1; i < n; ++i) dot = b.add(dot, b.mul(A[i][j], w[i]));
      const mj::Value s = b.mul(tau[j], dot);
      new_w.push_back(b.sub(w[j], s));
      for (int i = j + 1; i < n; ++i)
        new_w.push_back(b.sub(w[i], b.mul(s, A[i][j])));
      b.br(merge, new_w);
      b.set_block(merge);
      for (int i = j; i < n; ++i)
        w[i] = b.param(merge, static_cast<size_t>(i - j));
    }
    // Back-substitute R * x = w
    mj::Value xv[4];
    for (int i = n - 1; i >= 0; --i) {
      mj::Value s = w[i];
      for (int c = i + 1; c < n; ++c) s = b.sub(s, b.mul(A[i][c], xv[c]));
      xv[i] = b.div(s, A[i][i]);
    }
    for (int r = 0; r < n; ++r)
      ir_store_d(b, xv[r], x_ptr, b.add(off, b.ci64(r)));
  });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_qr_solve_bwd_small(const mj::Target& target, int n, mj::Code& code,
                              std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I32},
                    0b011111110};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value k = b.arg(0);
  const mj::Value a_ptr = b.arg(1);
  const mj::Value x_ptr = b.arg(2);
  const mj::Value g_ptr = b.arg(3);
  const mj::Value qr_in = b.arg(4);
  const mj::Value tau_in = b.arg(5);
  const mj::Value aa_ptr = b.arg(6);
  const mj::Value ab_ptr = b.arg(7);
  const mj::Value flags = b.arg(8);
  const mj::Value div_var = b.band(flags, b.ci32(1));
  const mj::Value dvd_var = b.band(flags, b.ci32(2));

  const mj::MemTag tag_s{/*alias=*/15, false, false};
  const mj::Value qr_buf = b.alloca_(static_cast<uint32_t>(n * n * 8));
  const mj::Value tau_buf = b.alloca_(static_cast<uint32_t>(n * 8));

  const mj::Value has_saved = b.band(b.cmp(mj::Cond::Ne, qr_in, b.ci64(0)),
                                     b.cmp(mj::Cond::Ne, tau_in, b.ci64(0)));
  ir_if_else(
      b, has_saved,
      [&]() {
        for (int p = 0; p < n * n; ++p) {
          const mj::Value v = b.load(mj::Type::F64, qr_in, p * 8);
          b.store(v, qr_buf, p * 8, tag_s);
        }
        for (int j = 0; j < n; ++j) {
          const mj::Value t = b.load(mj::Type::F64, tau_in, j * 8);
          b.store(t, tau_buf, j * 8, tag_s);
        }
      },
      [&]() {
        mj::Value A[4][4], tau[4];
        for (int c = 0; c < n; ++c)
          for (int r = 0; r < n; ++r)
            A[r][c] = b.load(mj::Type::F64, a_ptr, (r + c * n) * 8);
        emit_qr_regs(b, n, A, tau);
        for (int c = 0; c < n; ++c)
          for (int r = 0; r < n; ++r)
            b.store(A[r][c], qr_buf, (r + c * n) * 8, tag_s);
        for (int j = 0; j < n; ++j) b.store(tau[j], tau_buf, j * 8, tag_s);
      });

  mj::Value QR[4][4], tau[4];
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < n; ++r)
      QR[r][c] = b.load(mj::Type::F64, qr_buf, (r + c * n) * 8, tag_s);
  for (int j = 0; j < n; ++j) {
    tau[j] = b.load(mj::Type::F64, tau_buf, j * 8, tag_s);
    b.trap_if(ir_is_not_finite(b, QR[j][j]), 1);
    b.trap_if(b.cmp(mj::Cond::Eq, QR[j][j], b.cf64(0.0)), 1);
  }

  const mj::Value n_v = b.ci64(n);
  ir_for(b, b.ci64(0), k, [&](mj::Value col) {
    const mj::Value off = b.mul(col, n_v);
    mj::Value z[4];
    // Solve R^T * z = g (forward substitution)
    for (int i = 0; i < n; ++i) {
      mj::Value s = ir_load_d(b, g_ptr, b.add(off, b.ci64(i)));
      for (int c = 0; c < i; ++c) s = b.sub(s, b.mul(QR[c][i], z[c]));
      z[i] = b.div(s, QR[i][i]);
    }
    // Apply Q = H_0 H_1 ... H_{n-2} (so run j = n-2 down to 0), skipping
    // identity reflectors (tau == 0) so zero * Inf cannot produce NaN.
    for (int j = n - 2; j >= 0; --j) {
      const mj::Value nz = b.cmp(mj::Cond::Ne, tau[j], b.cf64(0.0));
      std::vector<mj::Value> old_z, new_z;
      std::vector<mj::Type> z_types;
      for (int i = j; i < n; ++i) {
        old_z.push_back(z[i]);
        z_types.push_back(mj::Type::F64);
      }
      const mj::Block apply = b.block({});
      const mj::Block merge = b.block(z_types);
      b.br_cond(nz, apply, {}, merge, old_z);
      b.set_block(apply);
      mj::Value dot = z[j];
      for (int i = j + 1; i < n; ++i) dot = b.add(dot, b.mul(QR[i][j], z[i]));
      const mj::Value s = b.mul(tau[j], dot);
      new_z.push_back(b.sub(z[j], s));
      for (int i = j + 1; i < n; ++i)
        new_z.push_back(b.sub(z[i], b.mul(s, QR[i][j])));
      b.br(merge, new_z);
      b.set_block(merge);
      for (int i = j; i < n; ++i)
        z[i] = b.param(merge, static_cast<size_t>(i - j));
    }
    ir_if(b, dvd_var, [&]() {
      for (int r = 0; r < n; ++r) {
        const mj::Value idx = b.add(off, b.ci64(r));
        const mj::Value cur = ir_load_d(b, ab_ptr, idx);
        ir_store_d(b, b.add(cur, z[r]), ab_ptr, idx);
      }
    });
    ir_if(b, div_var, [&]() {
      mj::Value xv[4];
      for (int c = 0; c < n; ++c)
        xv[c] = ir_load_d(b, x_ptr, b.add(off, b.ci64(c)));
      for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
          const int p = (r + c * n) * 8;
          const mj::Value cur = b.load(mj::Type::F64, aa_ptr, p);
          b.store(b.sub(cur, b.mul(z[r], xv[c])), aa_ptr, p);
        }
      }
    });
  });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_mnc_fwd_small(const mj::Target& target, int n, mj::Code& code,
                         std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I32},
                    0b011111};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value y_ptr = b.arg(0);
  const mj::Value mu_ptr = b.arg(1);
  const mj::Value l_ptr = b.arg(2);
  const mj::Value scratch = b.arg(3);
  const mj::Value out_quad = b.arg(4);
  const mj::Value flags = b.arg(5);  // bits 0..2=mask, bit 3=record

  mj::Value L[4][4];
  mj::Value d[4], h[4];
  for (int c = 0; c < n; ++c) {
    for (int r = c; r < n; ++r) {
      L[r][c] = b.load(mj::Type::F64, l_ptr, (r + c * n) * 8);
    }
  }
  for (int i = 0; i < n; ++i) {
    // Subnormal or non-finite L diagonals diverge between division and
    // LAPACK reciprocal-first solve (e.g. 0 * (1 / 1e-310) = NaN).
    b.trap_if(b.bor(ir_is_not_finite(b, L[i][i]),
                    b.cmp(mj::Cond::Lt, L[i][i], b.cf64(1e-300))),
              1);
    const mj::Value yi = b.load(mj::Type::F64, y_ptr, i * 8);
    const mj::Value mui = b.load(mj::Type::F64, mu_ptr, i * 8);
    d[i] = b.sub(yi, mui);
  }
  emit_fwd_sub_regs(b, n, L, d, h);

  mj::Value quad = b.cf64(0.0);
  for (int i = 0; i < n; ++i) {
    quad = b.add(quad, b.mul(h[i], h[i]));
  }
  b.store(b.mul(b.cf64(-0.5), quad), out_quad, 0);

  const mj::Value record = b.band(flags, b.ci32(8));
  ir_if(b, record, [&]() {
    mj::Value s[4];
    emit_bwd_sub_lt_regs(b, n, L, h, s);
    const mj::Value m0 = b.band(flags, b.ci32(1));
    const mj::Value m1 = b.band(flags, b.ci32(2));
    const mj::Value m2 = b.band(flags, b.ci32(4));
    const mj::Value zero = b.cf64(0.0);
    for (int i = 0; i < n; ++i) {
      b.store(b.select(m0, b.neg(s[i]), zero), scratch, i * 8);
      b.store(b.select(m1, s[i], zero), scratch, (n + i) * 8);
    }
    ir_if_else(
        b, m2,
        [&]() {
          // Compute inv_L = L^{-1} (lower triangular) directly in registers
          // and store partial_L = s * h^T - inv_L^T.
          mj::Value invL[4][4];
          for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) {
              if (r < c) {
                invL[r][c] = zero;
              } else if (r == c) {
                invL[r][c] = b.div(b.cf64(1.0), L[r][r]);
              } else {
                mj::Value sum = zero;
                for (int p = c; p < r; ++p)
                  sum = b.add(sum, b.mul(L[r][p], invL[p][c]));
                invL[r][c] = b.div(b.neg(sum), L[r][r]);
              }
            }
          }
          for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) {
              // inv_L^T(r, c) == inv_L(c, r)
              const mj::Value p = b.sub(b.mul(s[r], h[c]), invL[c][r]);
              b.trap_if(ir_is_not_finite(b, p), 1);
              b.store(p, scratch, (2 * n + r + c * n) * 8);
            }
          }
          for (int i = 0; i < n; ++i) b.trap_if(ir_is_not_finite(b, s[i]), 1);
        },
        [&]() {
          for (int p = 0; p < n * n; ++p)
            b.store(zero, scratch, (2 * n + p) * 8);
        });
  });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

// ---- General runtime-n stack-scratch builders (n = 1..16) -----------------

// Emits Cholesky A -> L_buf (column-major, stride n) using stack buffer L_buf.
// Checks symmetry (if check_sym), finiteness, and positive pivots.
void emit_potrf_gen(mj::Builder& b, mj::Value n, mj::Value a_ptr, mj::Value lda,
                    mj::Value l_buf, bool check_sym, mj::Value sym_tol,
                    mj::MemTag tag_s) {
  ir_if(b, b.ci32(check_sym ? 1 : 0), [&]() {
    ir_for(b, b.ci64(0), n, [&](mj::Value c) {
      ir_for(b, b.add(c, b.ci64(1)), n, [&](mj::Value r) {
        const mj::Value a_rc = ir_load_d(b, a_ptr, ir_idx2d(b, r, c, lda));
        const mj::Value a_cr = ir_load_d(b, a_ptr, ir_idx2d(b, c, r, lda));
        b.trap_if(ir_is_not_sym(b, a_rc, a_cr, sym_tol), 1);
      });
    });
  });

  ir_for(b, b.ci64(0), n, [&](mj::Value j) {
    const mj::Value ajj = ir_load_d(b, a_ptr, ir_idx2d(b, j, j, lda));
    b.trap_if(ir_is_not_finite(b, ajj), 1);
    const mj::Value s =
        ir_fold(b, b.ci64(0), j, ajj, [&](mj::Value p, mj::Value acc) {
          const mj::Value ljp =
              ir_load_d(b, l_buf, ir_idx2d(b, j, p, n), tag_s);
          return b.sub(acc, b.mul(ljp, ljp));
        });
    b.trap_if(ir_is_not_pos_finite(b, s), 1);
    b.trap_if(
        b.bxor(b.cmp(mj::Cond::Gt, s, b.mul(b.cf64(1e-4), ajj)), b.ci32(1)), 1);
    const mj::Value ljj = b.sqrt(s);
    b.trap_if(ir_is_not_pos_finite(b, ljj), 1);
    ir_store_d(b, ljj, l_buf, ir_idx2d(b, j, j, n), tag_s);

    ir_for(b, b.add(j, b.ci64(1)), n, [&](mj::Value i) {
      const mj::Value aij = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
      b.trap_if(ir_is_not_finite(b, aij), 1);
      const mj::Value t =
          ir_fold(b, b.ci64(0), j, aij, [&](mj::Value p, mj::Value acc) {
            const mj::Value lip =
                ir_load_d(b, l_buf, ir_idx2d(b, i, p, n), tag_s);
            const mj::Value ljp =
                ir_load_d(b, l_buf, ir_idx2d(b, j, p, n), tag_s);
            return b.sub(acc, b.mul(lip, ljp));
          });
      ir_store_d(b, b.div(t, ljj), l_buf, ir_idx2d(b, i, j, n), tag_s);
    });
  });
}

// Forward substitution L * y = y (in place on contiguous vector y of length n)
void emit_fwd_sub_gen(mj::Builder& b, mj::Value n, mj::Value l_buf,
                      mj::Value y_buf, mj::MemTag tag_s) {
  ir_for(b, b.ci64(0), n, [&](mj::Value i) {
    const mj::Value init = ir_load_d(b, y_buf, i, tag_s);
    const mj::Value s =
        ir_fold(b, b.ci64(0), i, init, [&](mj::Value p, mj::Value acc) {
          const mj::Value lip =
              ir_load_d(b, l_buf, ir_idx2d(b, i, p, n), tag_s);
          const mj::Value yp = ir_load_d(b, y_buf, p, tag_s);
          return b.sub(acc, b.mul(lip, yp));
        });
    const mj::Value lii = ir_load_d(b, l_buf, ir_idx2d(b, i, i, n), tag_s);
    ir_store_d(b, b.div(s, lii), y_buf, i, tag_s);
  });
}

// Back substitution L^T * x = x (in place on contiguous vector x of length n)
void emit_bwd_sub_lt_gen(mj::Builder& b, mj::Value n, mj::Value l_buf,
                         mj::Value x_buf, mj::MemTag tag_s) {
  ir_for_rev(b, b.ci64(0), n, [&](mj::Value i) {
    const mj::Value init = ir_load_d(b, x_buf, i, tag_s);
    const mj::Value s = ir_fold(
        b, b.add(i, b.ci64(1)), n, init, [&](mj::Value p, mj::Value acc) {
          const mj::Value lpi =
              ir_load_d(b, l_buf, ir_idx2d(b, p, i, n), tag_s);
          const mj::Value xp = ir_load_d(b, x_buf, p, tag_s);
          return b.sub(acc, b.mul(lpi, xp));
        });
    const mj::Value lii = ir_load_d(b, l_buf, ir_idx2d(b, i, i, n), tag_s);
    ir_store_d(b, b.div(s, lii), x_buf, i, tag_s);
  });
}

// Vectorized forward/back solve Y * L * L^T = B on `lanes` contiguous rows.
// yv_buf holds n vectors of type F64V (aligned to 16 bytes, size n*lanes*8).
void emit_spd_solve_vec_gen(mj::Builder& b, mj::Value n, mj::Value l_buf,
                            mj::Value yv_buf, mj::MemTag tag_s) {
  const mj::Value lanes_v = b.ci64(b.lanes());
  ir_for(b, b.ci64(0), n, [&](mj::Value i) {
    const mj::Value i_off = b.mul(i, lanes_v);
    const mj::Value init = b.load_idx(mj::Type::F64V, yv_buf, i_off, 3, tag_s);
    const mj::Value s =
        ir_fold(b, b.ci64(0), i, init, [&](mj::Value q, mj::Value acc) {
          const mj::Value liq =
              b.splat(ir_load_d(b, l_buf, ir_idx2d(b, i, q, n), tag_s));
          const mj::Value yq =
              b.load_idx(mj::Type::F64V, yv_buf, b.mul(q, lanes_v), 3, tag_s);
          return b.sub(acc, b.mul(yq, liq));
        });
    const mj::Value lii =
        b.splat(ir_load_d(b, l_buf, ir_idx2d(b, i, i, n), tag_s));
    b.store_idx(b.div(s, lii), yv_buf, i_off, 3, tag_s);
  });
  ir_for_rev(b, b.ci64(0), n, [&](mj::Value i) {
    const mj::Value i_off = b.mul(i, lanes_v);
    const mj::Value init = b.load_idx(mj::Type::F64V, yv_buf, i_off, 3, tag_s);
    const mj::Value s = ir_fold(
        b, b.add(i, b.ci64(1)), n, init, [&](mj::Value q, mj::Value acc) {
          const mj::Value lqi =
              b.splat(ir_load_d(b, l_buf, ir_idx2d(b, q, i, n), tag_s));
          const mj::Value yq =
              b.load_idx(mj::Type::F64V, yv_buf, b.mul(q, lanes_v), 3, tag_s);
          return b.sub(acc, b.mul(yq, lqi));
        });
    const mj::Value lii =
        b.splat(ir_load_d(b, l_buf, ir_idx2d(b, i, i, n), tag_s));
    b.store_idx(b.div(s, lii), yv_buf, i_off, 3, tag_s);
  });
}

bool build_potrf_gen(const mj::Target& target, mj::Code& code,
                     std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value n = b.load(mj::Type::I64, p, 0);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 8);
  const mj::Value lda = b.load(mj::Type::I64, p, 16);
  const mj::Value l_ptr = b.load(mj::Type::I64, p, 24);
  const mj::Value ldl = b.load(mj::Type::I64, p, 32);
  const mj::Value sym_tol = b.load(mj::Type::F64, p, 40);

  const mj::MemTag tag_s{/*alias=*/15, false, false};
  const mj::Value l_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  emit_potrf_gen(b, n, a_ptr, lda, l_buf, /*check_sym=*/true, sym_tol, tag_s);
  const mj::Value l0 = ir_load_d(b, l_buf, b.ci64(0), tag_s);
  const mj::Value max_l =
      ir_fold(b, b.ci64(1), n, l0, [&](mj::Value i, mj::Value acc) {
        return ir_max2(b, acc,
                       ir_load_d(b, l_buf, ir_idx2d(b, i, i, n), tag_s));
      });
  const mj::Value min_l =
      ir_fold(b, b.ci64(1), n, l0, [&](mj::Value i, mj::Value acc) {
        const mj::Value v = ir_load_d(b, l_buf, ir_idx2d(b, i, i, n), tag_s);
        return b.select(b.cmp(mj::Cond::Le, v, acc), v, acc);
      });
  b.trap_if(b.cmp(mj::Cond::Le, min_l, b.mul(b.cf64(1e-2), max_l)), 1);

  ir_for(b, b.ci64(0), n, [&](mj::Value c) {
    ir_for(b, b.ci64(0), c, [&](mj::Value r) {
      ir_store_d(b, b.cf64(0.0), l_ptr, ir_idx2d(b, r, c, ldl));
    });
    ir_for(b, c, n, [&](mj::Value r) {
      const mj::Value v = ir_load_d(b, l_buf, ir_idx2d(b, r, c, n), tag_s);
      ir_store_d(b, v, l_ptr, ir_idx2d(b, r, c, ldl));
    });
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_chol_bwd_gen(const mj::Target& target, mj::Code& code,
                        std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value n = b.load(mj::Type::I64, p, 0);
  const mj::Value l_ptr = b.load(mj::Type::I64, p, 8);
  const mj::Value ldl = b.load(mj::Type::I64, p, 16);
  const mj::Value out_adj = b.load(mj::Type::I64, p, 24);
  const mj::Value ld_out = b.load(mj::Type::I64, p, 32);
  const mj::Value in_adj = b.load(mj::Type::I64, p, 40);
  const mj::Value ld_in = b.load(mj::Type::I64, p, 48);

  const mj::MemTag tag_s{/*alias=*/15, false, false};
  // adjL row-major, adjA column-major (matches unblocked_cholesky_lambda).
  const mj::Value adj_l = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value adj_a = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  ir_for(b, b.ci64(0), b.mul(n, n),
         [&](mj::Value idx) { ir_store_d(b, b.cf64(0.0), adj_a, idx, tag_s); });
  ir_for(b, b.ci64(0), n, [&](mj::Value i) {
    ir_for(b, b.ci64(0), b.add(i, b.ci64(1)), [&](mj::Value j) {
      const mj::Value v = ir_load_d(b, out_adj, ir_idx2d(b, i, j, ld_out));
      ir_store_d(b, v, adj_l, b.add(b.mul(i, n), j), tag_s);
    });
  });

  ir_for_rev(b, b.ci64(0), n, [&](mj::Value i) {
    ir_for_rev(b, b.ci64(0), b.add(i, b.ci64(1)), [&](mj::Value j) {
      const mj::Value lij = ir_load_d(b, l_ptr, ir_idx2d(b, i, j, ldl));
      const mj::Value ljj = ir_load_d(b, l_ptr, ir_idx2d(b, j, j, ldl));
      const mj::Value adjl_ij_idx = b.add(b.mul(i, n), j);
      const mj::Value adjl_ij = ir_load_d(b, adj_l, adjl_ij_idx, tag_s);
      const mj::Value aij_slot = b.alloca_(8, 8);
      ir_if_else(
          b, b.cmp(mj::Cond::Eq, i, j),
          [&]() {
            b.store(b.div(b.mul(b.cf64(0.5), adjl_ij), lij), aij_slot, 0,
                    tag_s);
          },
          [&]() {
            b.store(b.div(adjl_ij, ljj), aij_slot, 0, tag_s);
            const mj::Value adjl_jj_idx = b.add(b.mul(j, n), j);
            const mj::Value adjl_jj = ir_load_d(b, adj_l, adjl_jj_idx, tag_s);
            const mj::Value upd = b.div(b.mul(adjl_ij, lij), ljj);
            ir_store_d(b, b.sub(adjl_jj, upd), adj_l, adjl_jj_idx, tag_s);
          });
      const mj::Value aij = b.load(mj::Type::F64, aij_slot, 0, tag_s);
      ir_store_d(b, aij, adj_a, ir_idx2d(b, i, j, n), tag_s);
      ir_for_rev(b, b.ci64(0), j, [&](mj::Value q) {
        const mj::Value ljq = ir_load_d(b, l_ptr, ir_idx2d(b, j, q, ldl));
        const mj::Value liq = ir_load_d(b, l_ptr, ir_idx2d(b, i, q, ldl));
        const mj::Value idx_iq = b.add(b.mul(i, n), q);
        const mj::Value idx_jq = b.add(b.mul(j, n), q);
        ir_store_d(b,
                   b.sub(ir_load_d(b, adj_l, idx_iq, tag_s), b.mul(aij, ljq)),
                   adj_l, idx_iq, tag_s);
        ir_store_d(b,
                   b.sub(ir_load_d(b, adj_l, idx_jq, tag_s), b.mul(aij, liq)),
                   adj_l, idx_jq, tag_s);
      });
    });
  });

  ir_for(b, b.ci64(0), n, [&](mj::Value c) {
    ir_for(b, b.ci64(0), n, [&](mj::Value r) {
      const mj::Value v = ir_load_d(b, adj_a, ir_idx2d(b, r, c, n), tag_s);
      const mj::Value dst_idx = ir_idx2d(b, r, c, ld_in);
      ir_store_d(b, b.add(ir_load_d(b, in_adj, dst_idx), v), in_adj, dst_idx);
    });
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_fwd_gen(const mj::Target& target, bool left, mj::Code& code,
                       std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value n = b.load(mj::Type::I64, p, 0);
  const mj::Value k = b.load(mj::Type::I64, p, 8);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 16);
  const mj::Value lda = b.load(mj::Type::I64, p, 24);
  const mj::Value b_ptr = b.load(mj::Type::I64, p, 32);
  const mj::Value ldb = b.load(mj::Type::I64, p, 40);
  const mj::Value x_ptr = b.load(mj::Type::I64, p, 48);
  const mj::Value ldx = b.load(mj::Type::I64, p, 56);
  const mj::Value sym_tol = b.load(mj::Type::F64, p, 64);

  const mj::MemTag tag_s{/*alias=*/15, false, false};
  const mj::Value l_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value v_buf = b.alloca_(kMaxDim * 8, 16);
  emit_potrf_gen(b, n, a_ptr, lda, l_buf, /*check_sym=*/true, sym_tol, tag_s);

  if (!left) {
    // Vectorized right solve X * L * L^T = B across unit-stride rows.
    const int lanes = target.f64_lanes();
    const mj::Value lanes_v = b.ci64(lanes);
    const mj::Value yv_buf =
        b.alloca_(static_cast<uint32_t>(kMaxDim * lanes * 8), 16);
    const mj::Block vh = b.block({mj::Type::I64});
    const mj::Block vb = b.block({});
    const mj::Block tp = b.block({mj::Type::I64});
    const mj::Block th = b.block({mj::Type::I64});
    const mj::Block tb = b.block({});
    const mj::Block done = b.block({});
    b.br(vh, {b.ci64(0)});

    b.set_block(vh);
    const mj::Value rv = b.param(vh, 0);
    b.br_cond(b.cmp(mj::Cond::Le, b.add(rv, lanes_v), k), vb, {}, tp, {rv});

    b.set_block(vb);
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      const mj::Value bv =
          b.load_idx(mj::Type::F64V, b_ptr, ir_idx2d(b, rv, i, ldb), 3);
      b.store_idx(bv, yv_buf, b.mul(i, lanes_v), 3, tag_s);
    });
    emit_spd_solve_vec_gen(b, n, l_buf, yv_buf, tag_s);
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      const mj::Value xv =
          b.load_idx(mj::Type::F64V, yv_buf, b.mul(i, lanes_v), 3, tag_s);
      b.store_idx(xv, x_ptr, ir_idx2d(b, rv, i, ldx), 3);
    });
    b.br(vh, {b.add(rv, lanes_v)});

    b.set_block(tp);
    b.br(th, {b.param(tp, 0)});

    b.set_block(th);
    const mj::Value rs = b.param(th, 0);
    b.br_cond(b.cmp(mj::Cond::Lt, rs, k), tb, {}, done, {});

    b.set_block(tb);
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      ir_store_d(b, ir_load_d(b, b_ptr, ir_idx2d(b, rs, i, ldb)), v_buf, i,
                 tag_s);
    });
    emit_fwd_sub_gen(b, n, l_buf, v_buf, tag_s);
    emit_bwd_sub_lt_gen(b, n, l_buf, v_buf, tag_s);
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      ir_store_d(b, ir_load_d(b, v_buf, i, tag_s), x_ptr,
                 ir_idx2d(b, rs, i, ldx));
    });
    b.br(th, {b.add(rs, b.ci64(1))});

    b.set_block(done);
    b.ret(b.ci32(0));
    return compile_fn(fn, target, code, err);
  }

  ir_for(b, b.ci64(0), k, [&](mj::Value j) {
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      ir_store_d(b, ir_load_d(b, b_ptr, ir_idx2d(b, i, j, ldb)), v_buf, i,
                 tag_s);
    });
    emit_fwd_sub_gen(b, n, l_buf, v_buf, tag_s);
    emit_bwd_sub_lt_gen(b, n, l_buf, v_buf, tag_s);
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      ir_store_d(b, ir_load_d(b, v_buf, i, tag_s), x_ptr,
                 ir_idx2d(b, i, j, ldx));
    });
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_bwd_gen(const mj::Target& target, bool left, mj::Code& code,
                       std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value n = b.load(mj::Type::I64, p, 0);
  const mj::Value k = b.load(mj::Type::I64, p, 8);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 16);
  const mj::Value lda = b.load(mj::Type::I64, p, 24);
  const mj::Value x_ptr = b.load(mj::Type::I64, p, 32);
  const mj::Value ldx = b.load(mj::Type::I64, p, 40);
  const mj::Value g_ptr = b.load(mj::Type::I64, p, 48);
  const mj::Value ldg = b.load(mj::Type::I64, p, 56);
  const mj::Value aa_ptr = b.load(mj::Type::I64, p, 64);
  const mj::Value ld_aa = b.load(mj::Type::I64, p, 72);
  const mj::Value ab_ptr = b.load(mj::Type::I64, p, 80);
  const mj::Value ld_ab = b.load(mj::Type::I64, p, 88);
  const mj::Value flags = b.load(mj::Type::I32, p, 96);
  const mj::Value div_var = b.band(flags, b.ci32(1));
  const mj::Value dvd_var = b.band(flags, b.ci32(2));

  const mj::MemTag tag_s{/*alias=*/15, false, false};
  const mj::Value l_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value rhs_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value v_buf = b.alloca_(kMaxDim * 8, 16);
  emit_potrf_gen(b, n, a_ptr, lda, l_buf, /*check_sym=*/false, b.cf64(0.0),
                 tag_s);

  ir_if(b, div_var, [&]() {
    ir_for(b, b.ci64(0), b.mul(n, n), [&](mj::Value idx) {
      ir_store_d(b, b.cf64(0.0), rhs_buf, idx, tag_s);
    });
  });

  ir_if_else(
      b, dvd_var,
      [&]() {
        if (!left) {
          // Vectorized right-side backward: solve Y * A = G on `lanes`
          // contiguous rows at once, accumulate adj_b += Y, and if div_var
          // accumulate rhs_buf += Y^T * X using vector hadd or lane stores.
          const int lanes = target.f64_lanes();
          const mj::Value lanes_v = b.ci64(lanes);
          const mj::Value yv_buf =
              b.alloca_(static_cast<uint32_t>(kMaxDim * lanes * 8), 16);
          const mj::Value xv_buf =
              b.alloca_(static_cast<uint32_t>(kMaxDim * lanes * 8), 16);
          const mj::Block vh = b.block({mj::Type::I64});
          const mj::Block vb = b.block({});
          const mj::Block tp = b.block({mj::Type::I64});
          const mj::Block th = b.block({mj::Type::I64});
          const mj::Block tb = b.block({});
          const mj::Block done_r = b.block({});
          b.br(vh, {b.ci64(0)});

          b.set_block(vh);
          const mj::Value rv = b.param(vh, 0);
          b.br_cond(b.cmp(mj::Cond::Le, b.add(rv, lanes_v), k), vb, {}, tp,
                    {rv});

          b.set_block(vb);
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            const mj::Value gv =
                b.load_idx(mj::Type::F64V, g_ptr, ir_idx2d(b, rv, i, ldg), 3);
            b.store_idx(gv, yv_buf, b.mul(i, lanes_v), 3, tag_s);
          });
          emit_spd_solve_vec_gen(b, n, l_buf, yv_buf, tag_s);
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            const mj::Value yv =
                b.load_idx(mj::Type::F64V, yv_buf, b.mul(i, lanes_v), 3, tag_s);
            const mj::Value ab_idx = ir_idx2d(b, rv, i, ld_ab);
            const mj::Value cur = b.load_idx(mj::Type::F64V, ab_ptr, ab_idx, 3);
            b.store_idx(b.add(cur, yv), ab_ptr, ab_idx, 3);
          });
          ir_if(b, div_var, [&]() {
            ir_for(b, b.ci64(0), n, [&](mj::Value c) {
              const mj::Value xv =
                  b.load_idx(mj::Type::F64V, x_ptr, ir_idx2d(b, rv, c, ldx), 3);
              b.store_idx(xv, xv_buf, b.mul(c, lanes_v), 3, tag_s);
            });
            ir_for(b, b.ci64(0), n, [&](mj::Value c) {
              const mj::Value xcv = b.load_idx(mj::Type::F64V, xv_buf,
                                               b.mul(c, lanes_v), 3, tag_s);
              ir_for(b, b.ci64(0), n, [&](mj::Value r) {
                const mj::Value yrv = b.load_idx(mj::Type::F64V, yv_buf,
                                                 b.mul(r, lanes_v), 3, tag_s);
                const mj::Value ridx = ir_idx2d(b, r, c, n);
                const mj::Value cur = ir_load_d(b, rhs_buf, ridx, tag_s);
                ir_store_d(b, b.add(cur, b.hadd(b.mul(yrv, xcv))), rhs_buf,
                           ridx, tag_s);
              });
            });
          });
          b.br(vh, {b.add(rv, lanes_v)});

          b.set_block(tp);
          b.br(th, {b.param(tp, 0)});

          b.set_block(th);
          const mj::Value rs = b.param(th, 0);
          b.br_cond(b.cmp(mj::Cond::Lt, rs, k), tb, {}, done_r, {});

          b.set_block(tb);
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            ir_store_d(b, ir_load_d(b, g_ptr, ir_idx2d(b, rs, i, ldg)), v_buf,
                       i, tag_s);
          });
          emit_fwd_sub_gen(b, n, l_buf, v_buf, tag_s);
          emit_bwd_sub_lt_gen(b, n, l_buf, v_buf, tag_s);
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            const mj::Value idx = ir_idx2d(b, rs, i, ld_ab);
            const mj::Value yv = ir_load_d(b, v_buf, i, tag_s);
            ir_store_d(b, b.add(ir_load_d(b, ab_ptr, idx), yv), ab_ptr, idx);
          });
          ir_if(b, div_var, [&]() {
            ir_for(b, b.ci64(0), n, [&](mj::Value c) {
              const mj::Value xc = ir_load_d(b, x_ptr, ir_idx2d(b, rs, c, ldx));
              ir_for(b, b.ci64(0), n, [&](mj::Value r) {
                const mj::Value yr = ir_load_d(b, v_buf, r, tag_s);
                const mj::Value ridx = ir_idx2d(b, r, c, n);
                ir_store_d(
                    b, b.add(ir_load_d(b, rhs_buf, ridx, tag_s), b.mul(yr, xc)),
                    rhs_buf, ridx, tag_s);
              });
            });
          });
          b.br(th, {b.add(rs, b.ci64(1))});

          b.set_block(done_r);
        } else {
          ir_for(b, b.ci64(0), k, [&](mj::Value j) {
            ir_for(b, b.ci64(0), n, [&](mj::Value i) {
              ir_store_d(b, ir_load_d(b, g_ptr, ir_idx2d(b, i, j, ldg)), v_buf,
                         i, tag_s);
            });
            emit_fwd_sub_gen(b, n, l_buf, v_buf, tag_s);
            emit_bwd_sub_lt_gen(b, n, l_buf, v_buf, tag_s);
            ir_for(b, b.ci64(0), n, [&](mj::Value i) {
              const mj::Value idx = ir_idx2d(b, i, j, ld_ab);
              const mj::Value yv = ir_load_d(b, v_buf, i, tag_s);
              ir_store_d(b, b.add(ir_load_d(b, ab_ptr, idx), yv), ab_ptr, idx);
            });
            ir_if(b, div_var, [&]() {
              ir_for(b, b.ci64(0), n, [&](mj::Value c) {
                const mj::Value xc =
                    ir_load_d(b, x_ptr, ir_idx2d(b, c, j, ldx));
                ir_for(b, b.ci64(0), n, [&](mj::Value r) {
                  const mj::Value yr = ir_load_d(b, v_buf, r, tag_s);
                  const mj::Value ridx = ir_idx2d(b, r, c, n);
                  ir_store_d(
                      b,
                      b.add(ir_load_d(b, rhs_buf, ridx, tag_s), b.mul(yr, xc)),
                      rhs_buf, ridx, tag_s);
                });
              });
            });
          });
        }
        ir_if(b, div_var, [&]() {
          ir_for(b, b.ci64(0), n, [&](mj::Value c) {
            ir_for(b, b.ci64(0), n, [&](mj::Value r) {
              const mj::Value v =
                  ir_load_d(b, rhs_buf, ir_idx2d(b, r, c, n), tag_s);
              const mj::Value idx = ir_idx2d(b, r, c, ld_aa);
              ir_store_d(b, b.sub(ir_load_d(b, aa_ptr, idx), v), aa_ptr, idx);
            });
          });
        });
      },
      [&]() {
        ir_if(b, div_var, [&]() {
          ir_for(b, b.ci64(0), k, [&](mj::Value j) {
            ir_for(b, b.ci64(0), n, [&](mj::Value c) {
              const mj::Value x_idx =
                  left ? ir_idx2d(b, c, j, ldx) : ir_idx2d(b, j, c, ldx);
              const mj::Value xc = ir_load_d(b, x_ptr, x_idx);
              ir_for(b, b.ci64(0), n, [&](mj::Value r) {
                const mj::Value g_idx =
                    left ? ir_idx2d(b, r, j, ldg) : ir_idx2d(b, j, r, ldg);
                const mj::Value gr = ir_load_d(b, g_ptr, g_idx);
                const mj::Value ridx = ir_idx2d(b, r, c, n);
                ir_store_d(
                    b, b.add(ir_load_d(b, rhs_buf, ridx, tag_s), b.mul(gr, xc)),
                    rhs_buf, ridx, tag_s);
              });
            });
          });
          ir_for(b, b.ci64(0), n, [&](mj::Value c) {
            ir_for(b, b.ci64(0), n, [&](mj::Value r) {
              ir_store_d(b, ir_load_d(b, rhs_buf, ir_idx2d(b, r, c, n), tag_s),
                         v_buf, r, tag_s);
            });
            emit_fwd_sub_gen(b, n, l_buf, v_buf, tag_s);
            emit_bwd_sub_lt_gen(b, n, l_buf, v_buf, tag_s);
            ir_for(b, b.ci64(0), n, [&](mj::Value r) {
              const mj::Value idx = ir_idx2d(b, r, c, ld_aa);
              const mj::Value wv = ir_load_d(b, v_buf, r, tag_s);
              ir_store_d(b, b.sub(ir_load_d(b, aa_ptr, idx), wv), aa_ptr, idx);
            });
          });
        });
      });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_trsm_gen(const mj::Target& target, mj::Code& code,
                    std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value n = b.load(mj::Type::I64, p, 0);
  const mj::Value k = b.load(mj::Type::I64, p, 8);
  const mj::Value flags = b.load(mj::Type::I32, p, 16);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 24);
  const mj::Value lda = b.load(mj::Type::I64, p, 32);
  const mj::Value b_ptr = b.load(mj::Type::I64, p, 40);
  const mj::Value ldb = b.load(mj::Type::I64, p, 48);

  const mj::Value left = b.band(flags, b.ci32(1));
  const mj::Value lower = b.band(flags, b.ci32(2));
  const mj::Value trans = b.band(flags, b.ci32(4));
  const mj::Value unit = b.band(flags, b.ci32(8));

  // Verify non-zero, non-subnormal, finite diagonal if non-unit (matching
  // LAPACK reciprocal-overflow behavior for subnormal pivots below ~5.6e-309).
  ir_if(b, b.bxor(unit, b.ci32(8)), [&]() {
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      const mj::Value d = ir_load_d(b, a_ptr, ir_idx2d(b, i, i, lda));
      b.trap_if(ir_is_not_finite(b, d), 1);
      b.trap_if(b.cmp(mj::Cond::Lt, b.abs(d), b.cf64(1e-300)), 1);
    });
  });

  // Effective triangular form: effective_lower = (lower != 0) ^ (trans != 0).
  // For left solve:  effective_lower ? forward sub : back sub.
  // For right solve: X * op(A) = B  <=>  op(A)^T * X^T = B^T.
  //   So effective_lower_for_T = (lower != 0) == (trans != 0).
  const mj::MemTag tag_s{/*alias=*/15, false, false};
  const mj::Value v_buf = b.alloca_(kMaxDim * 8, 16);
  const mj::Value eff_lower_left =
      b.cmp(mj::Cond::Ne, b.cmp(mj::Cond::Ne, lower, b.ci32(0)),
            b.cmp(mj::Cond::Ne, trans, b.ci32(0)));

  auto read_a = [&](mj::Value r, mj::Value c) -> mj::Value {
    const mj::Value rr = b.select(trans, c, r);
    const mj::Value cc = b.select(trans, r, c);
    return ir_load_d(b, a_ptr, ir_idx2d(b, rr, cc, lda));
  };

  ir_if_else(
      b, left,
      [&]() {
        // op(A) * X = B
        ir_for(b, b.ci64(0), k, [&](mj::Value j) {
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            ir_store_d(b, ir_load_d(b, b_ptr, ir_idx2d(b, i, j, ldb)), v_buf, i,
                       tag_s);
          });
          ir_if_else(
              b, eff_lower_left,
              [&]() {
                ir_for(b, b.ci64(0), n, [&](mj::Value i) {
                  const mj::Value s = ir_fold(
                      b, b.ci64(0), i, ir_load_d(b, v_buf, i, tag_s),
                      [&](mj::Value q, mj::Value acc) {
                        return b.sub(acc, b.mul(read_a(i, q),
                                                ir_load_d(b, v_buf, q, tag_s)));
                      });
                  const mj::Value d = b.select(unit, b.cf64(1.0), read_a(i, i));
                  ir_store_d(b, b.div(s, d), v_buf, i, tag_s);
                });
              },
              [&]() {
                ir_for_rev(b, b.ci64(0), n, [&](mj::Value i) {
                  const mj::Value s = ir_fold(
                      b, b.add(i, b.ci64(1)), n, ir_load_d(b, v_buf, i, tag_s),
                      [&](mj::Value q, mj::Value acc) {
                        return b.sub(acc, b.mul(read_a(i, q),
                                                ir_load_d(b, v_buf, q, tag_s)));
                      });
                  const mj::Value d = b.select(unit, b.cf64(1.0), read_a(i, i));
                  ir_store_d(b, b.div(s, d), v_buf, i, tag_s);
                });
              });
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            ir_store_d(b, ir_load_d(b, v_buf, i, tag_s), b_ptr,
                       ir_idx2d(b, i, j, ldb));
          });
        });
      },
      [&]() {
        // X * op(A) = B  <=>  op(A)^T * X^T = B^T
        ir_for(b, b.ci64(0), k, [&](mj::Value r) {
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            ir_store_d(b, ir_load_d(b, b_ptr, ir_idx2d(b, r, i, ldb)), v_buf, i,
                       tag_s);
          });
          ir_if_else(
              b, eff_lower_left,
              [&]() {
                // op(A) lower => op(A)^T upper => back substitution
                ir_for_rev(b, b.ci64(0), n, [&](mj::Value i) {
                  const mj::Value s = ir_fold(
                      b, b.add(i, b.ci64(1)), n, ir_load_d(b, v_buf, i, tag_s),
                      [&](mj::Value q, mj::Value acc) {
                        return b.sub(acc, b.mul(read_a(q, i),
                                                ir_load_d(b, v_buf, q, tag_s)));
                      });
                  const mj::Value d = b.select(unit, b.cf64(1.0), read_a(i, i));
                  ir_store_d(b, b.div(s, d), v_buf, i, tag_s);
                });
              },
              [&]() {
                // op(A) upper => op(A)^T lower => forward substitution
                ir_for(b, b.ci64(0), n, [&](mj::Value i) {
                  const mj::Value s = ir_fold(
                      b, b.ci64(0), i, ir_load_d(b, v_buf, i, tag_s),
                      [&](mj::Value q, mj::Value acc) {
                        return b.sub(acc, b.mul(read_a(q, i),
                                                ir_load_d(b, v_buf, q, tag_s)));
                      });
                  const mj::Value d = b.select(unit, b.cf64(1.0), read_a(i, i));
                  ir_store_d(b, b.div(s, d), v_buf, i, tag_s);
                });
              });
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            ir_store_d(b, ir_load_d(b, v_buf, i, tag_s), b_ptr,
                       ir_idx2d(b, r, i, ldb));
          });
        });
      });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

// Emits Householder QR factorization in place on m x n A (stride lda).
void emit_geqrf_inplace(mj::Builder& b, mj::Value m, mj::Value n,
                        mj::Value a_ptr, mj::Value lda, mj::Value tau_ptr,
                        mj::MemTag) {
  ir_for(b, b.ci64(0), n, [&](mj::Value j) {
    const mj::Value x0_idx = ir_idx2d(b, j, j, lda);
    const mj::Value x0 = ir_load_d(b, a_ptr, x0_idx);
    b.trap_if(ir_is_not_finite(b, x0), 1);

    const mj::Value j1 = b.add(j, b.ci64(1));
    const mj::Value max_abs =
        ir_fold(b, j1, m, b.abs(x0), [&](mj::Value i, mj::Value acc) {
          const mj::Value xi = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
          return ir_max2(b, acc, b.abs(xi));
        });
    b.trap_if(ir_is_bad_scale(b, max_abs), 1);

    const mj::Value tail_sq =
        ir_fold(b, j1, m, b.cf64(0.0), [&](mj::Value i, mj::Value acc) {
          const mj::Value xi = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
          return b.add(acc, b.mul(xi, xi));
        });
    const mj::Value tail_zero = b.cmp(mj::Cond::Eq, tail_sq, b.cf64(0.0));
    ir_if_else(
        b, tail_zero, [&]() { ir_store_d(b, b.cf64(0.0), tau_ptr, j); },
        [&]() {
          const mj::Value norm = b.sqrt(b.add(b.mul(x0, x0), tail_sq));
          const mj::Value beta =
              b.select(b.cmp(mj::Cond::Ge, x0, b.cf64(0.0)), b.neg(norm), norm);
          const mj::Value v0 = b.sub(x0, beta);
          const mj::Value tau_j = b.div(b.sub(beta, x0), beta);
          ir_store_d(b, tau_j, tau_ptr, j);
          ir_store_d(b, beta, a_ptr, x0_idx);
          ir_for(b, j1, m, [&](mj::Value i) {
            const mj::Value idx = ir_idx2d(b, i, j, lda);
            ir_store_d(b, b.div(ir_load_d(b, a_ptr, idx), v0), a_ptr, idx);
          });
          ir_for(b, j1, n, [&](mj::Value c) {
            const mj::Value top_idx = ir_idx2d(b, j, c, lda);
            const mj::Value dot =
                ir_fold(b, j1, m, ir_load_d(b, a_ptr, top_idx),
                        [&](mj::Value i, mj::Value acc) {
                          const mj::Value vi =
                              ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
                          const mj::Value ai =
                              ir_load_d(b, a_ptr, ir_idx2d(b, i, c, lda));
                          return b.add(acc, b.mul(vi, ai));
                        });
            const mj::Value s = b.mul(tau_j, dot);
            ir_store_d(b, b.sub(ir_load_d(b, a_ptr, top_idx), s), a_ptr,
                       top_idx);
            ir_for(b, j1, m, [&](mj::Value i) {
              const mj::Value vi = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
              const mj::Value idx = ir_idx2d(b, i, c, lda);
              ir_store_d(b, b.sub(ir_load_d(b, a_ptr, idx), b.mul(s, vi)),
                         a_ptr, idx);
            });
          });
        });
  });
}

bool build_geqrf_gen(const mj::Target& target, mj::Code& code,
                     std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value m = b.load(mj::Type::I64, p, 0);
  const mj::Value n = b.load(mj::Type::I64, p, 8);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 16);
  const mj::Value lda = b.load(mj::Type::I64, p, 24);
  const mj::Value tau_ptr = b.load(mj::Type::I64, p, 32);
  const mj::MemTag tag_s{/*alias=*/15, false, false};
  emit_geqrf_inplace(b, m, n, a_ptr, lda, tau_ptr, tag_s);
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_orgqr_gen(const mj::Target& target, mj::Code& code,
                     std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value m = b.load(mj::Type::I64, p, 0);
  const mj::Value n = b.load(mj::Type::I64, p, 8);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 16);
  const mj::Value lda = b.load(mj::Type::I64, p, 24);
  const mj::Value tau_ptr = b.load(mj::Type::I64, p, 32);

  ir_for_rev(b, b.ci64(0), n, [&](mj::Value j) {
    const mj::Value j1 = b.add(j, b.ci64(1));
    const mj::Value tau_j = ir_load_d(b, tau_ptr, j);
    // Apply H_j to trailing columns c = j+1..n-1.
    ir_if(b, b.cmp(mj::Cond::Ne, tau_j, b.cf64(0.0)), [&]() {
      ir_for(b, j1, n, [&](mj::Value c) {
        const mj::Value dot =
            ir_fold(b, j1, m, b.cf64(0.0), [&](mj::Value i, mj::Value acc) {
              const mj::Value vi = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
              const mj::Value qc = ir_load_d(b, a_ptr, ir_idx2d(b, i, c, lda));
              return b.add(acc, b.mul(vi, qc));
            });
        const mj::Value s = b.mul(tau_j, dot);
        ir_store_d(b, b.neg(s), a_ptr, ir_idx2d(b, j, c, lda));
        ir_for(b, j1, m, [&](mj::Value i) {
          const mj::Value vi = ir_load_d(b, a_ptr, ir_idx2d(b, i, j, lda));
          const mj::Value idx = ir_idx2d(b, i, c, lda);
          ir_store_d(b, b.sub(ir_load_d(b, a_ptr, idx), b.mul(s, vi)), a_ptr,
                     idx);
        });
      });
    });
    // Form column j of Q.
    ir_for(b, b.ci64(0), j, [&](mj::Value i) {
      ir_store_d(b, b.cf64(0.0), a_ptr, ir_idx2d(b, i, j, lda));
    });
    ir_store_d(b, b.sub(b.cf64(1.0), tau_j), a_ptr, ir_idx2d(b, j, j, lda));
    ir_for(b, j1, m, [&](mj::Value i) {
      const mj::Value idx = ir_idx2d(b, i, j, lda);
      ir_store_d(b, b.mul(b.neg(tau_j), ir_load_d(b, a_ptr, idx)), a_ptr, idx);
    });
  });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_qr_fwd_gen(const mj::Target& target, mj::Code& code,
                      std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value n = b.load(mj::Type::I64, p, 0);
  const mj::Value k = b.load(mj::Type::I64, p, 8);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 16);
  const mj::Value lda = b.load(mj::Type::I64, p, 24);
  const mj::Value b_ptr = b.load(mj::Type::I64, p, 32);
  const mj::Value ldb = b.load(mj::Type::I64, p, 40);
  const mj::Value x_ptr = b.load(mj::Type::I64, p, 48);
  const mj::Value ldx = b.load(mj::Type::I64, p, 56);
  const mj::Value qr_out = b.load(mj::Type::I64, p, 64);
  const mj::Value tau_out = b.load(mj::Type::I64, p, 72);

  const mj::MemTag tag_s{/*alias=*/15, false, false};
  const mj::Value qr_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value tau_buf = b.alloca_(kMaxDim * 8, 16);
  const mj::Value w_buf = b.alloca_(kMaxDim * 8, 16);

  ir_for(b, b.ci64(0), n, [&](mj::Value c) {
    ir_for(b, b.ci64(0), n, [&](mj::Value r) {
      ir_store_d(b, ir_load_d(b, a_ptr, ir_idx2d(b, r, c, lda)), qr_buf,
                 ir_idx2d(b, r, c, n), tag_s);
    });
  });
  emit_geqrf_inplace(b, n, n, qr_buf, n, tau_buf, tag_s);

  // Trap if any diagonal of R is zero, non-finite, or ill-conditioned
  // (min |r_ii| <= 1e-4 * max |r_ii|).
  ir_for(b, b.ci64(0), n, [&](mj::Value i) {
    const mj::Value rii = ir_load_d(b, qr_buf, ir_idx2d(b, i, i, n), tag_s);
    b.trap_if(ir_is_not_finite(b, rii), 1);
    b.trap_if(b.cmp(mj::Cond::Eq, rii, b.cf64(0.0)), 1);
  });
  const mj::Value r0_abs = b.abs(ir_load_d(b, qr_buf, b.ci64(0), tag_s));
  const mj::Value max_r =
      ir_fold(b, b.ci64(1), n, r0_abs, [&](mj::Value i, mj::Value acc) {
        const mj::Value ar =
            b.abs(ir_load_d(b, qr_buf, ir_idx2d(b, i, i, n), tag_s));
        return ir_max2(b, acc, ar);
      });
  const mj::Value min_r =
      ir_fold(b, b.ci64(1), n, r0_abs, [&](mj::Value i, mj::Value acc) {
        const mj::Value ar =
            b.abs(ir_load_d(b, qr_buf, ir_idx2d(b, i, i, n), tag_s));
        return b.select(b.cmp(mj::Cond::Le, ar, acc), ar, acc);
      });
  b.trap_if(b.cmp(mj::Cond::Le, min_r, b.mul(b.cf64(1e-4), max_r)), 1);

  const mj::Value save = b.band(b.cmp(mj::Cond::Ne, qr_out, b.ci64(0)),
                                b.cmp(mj::Cond::Ne, tau_out, b.ci64(0)));
  ir_if(b, save, [&]() {
    ir_for(b, b.ci64(0), b.mul(n, n), [&](mj::Value idx) {
      ir_store_d(b, ir_load_d(b, qr_buf, idx, tag_s), qr_out, idx);
    });
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      ir_store_d(b, ir_load_d(b, tau_buf, i, tag_s), tau_out, i);
    });
  });

  ir_for(b, b.ci64(0), k, [&](mj::Value col) {
    ir_for(b, b.ci64(0), n, [&](mj::Value r) {
      ir_store_d(b, ir_load_d(b, b_ptr, ir_idx2d(b, r, col, ldb)), w_buf, r,
                 tag_s);
    });
    // Apply Q^T = H_{n-1} ... H_0
    ir_for(b, b.ci64(0), n, [&](mj::Value j) {
      const mj::Value tau_j = ir_load_d(b, tau_buf, j, tag_s);
      ir_if(b, b.cmp(mj::Cond::Ne, tau_j, b.cf64(0.0)), [&]() {
        const mj::Value j1 = b.add(j, b.ci64(1));
        const mj::Value dot =
            ir_fold(b, j1, n, ir_load_d(b, w_buf, j, tag_s),
                    [&](mj::Value i, mj::Value acc) {
                      const mj::Value vi =
                          ir_load_d(b, qr_buf, ir_idx2d(b, i, j, n), tag_s);
                      const mj::Value wi = ir_load_d(b, w_buf, i, tag_s);
                      return b.add(acc, b.mul(vi, wi));
                    });
        const mj::Value s = b.mul(tau_j, dot);
        ir_store_d(b, b.sub(ir_load_d(b, w_buf, j, tag_s), s), w_buf, j, tag_s);
        ir_for(b, j1, n, [&](mj::Value i) {
          const mj::Value vi =
              ir_load_d(b, qr_buf, ir_idx2d(b, i, j, n), tag_s);
          ir_store_d(b, b.sub(ir_load_d(b, w_buf, i, tag_s), b.mul(s, vi)),
                     w_buf, i, tag_s);
        });
      });
    });
    // Back-substitute R * x = w
    ir_for_rev(b, b.ci64(0), n, [&](mj::Value i) {
      const mj::Value s =
          ir_fold(b, b.add(i, b.ci64(1)), n, ir_load_d(b, w_buf, i, tag_s),
                  [&](mj::Value c, mj::Value acc) {
                    const mj::Value ric =
                        ir_load_d(b, qr_buf, ir_idx2d(b, i, c, n), tag_s);
                    const mj::Value xc = ir_load_d(b, w_buf, c, tag_s);
                    return b.sub(acc, b.mul(ric, xc));
                  });
      const mj::Value rii = ir_load_d(b, qr_buf, ir_idx2d(b, i, i, n), tag_s);
      ir_store_d(b, b.div(s, rii), w_buf, i, tag_s);
    });
    ir_for(b, b.ci64(0), n, [&](mj::Value r) {
      ir_store_d(b, ir_load_d(b, w_buf, r, tag_s), x_ptr,
                 ir_idx2d(b, r, col, ldx));
    });
  });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_qr_bwd_gen(const mj::Target& target, mj::Code& code,
                      std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value n = b.load(mj::Type::I64, p, 0);
  const mj::Value k = b.load(mj::Type::I64, p, 8);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 16);
  const mj::Value lda = b.load(mj::Type::I64, p, 24);
  const mj::Value x_ptr = b.load(mj::Type::I64, p, 32);
  const mj::Value ldx = b.load(mj::Type::I64, p, 40);
  const mj::Value g_ptr = b.load(mj::Type::I64, p, 48);
  const mj::Value ldg = b.load(mj::Type::I64, p, 56);
  const mj::Value qr_in = b.load(mj::Type::I64, p, 64);
  const mj::Value tau_in = b.load(mj::Type::I64, p, 72);
  const mj::Value aa_ptr = b.load(mj::Type::I64, p, 80);
  const mj::Value ld_aa = b.load(mj::Type::I64, p, 88);
  const mj::Value ab_ptr = b.load(mj::Type::I64, p, 96);
  const mj::Value ld_ab = b.load(mj::Type::I64, p, 104);
  const mj::Value flags = b.load(mj::Type::I32, p, 112);
  const mj::Value div_var = b.band(flags, b.ci32(1));
  const mj::Value dvd_var = b.band(flags, b.ci32(2));

  const mj::MemTag tag_s{/*alias=*/15, false, false};
  const mj::Value qr_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value tau_buf = b.alloca_(kMaxDim * 8, 16);
  const mj::Value z_buf = b.alloca_(kMaxDim * 8, 16);

  const mj::Value has_saved = b.band(b.cmp(mj::Cond::Ne, qr_in, b.ci64(0)),
                                     b.cmp(mj::Cond::Ne, tau_in, b.ci64(0)));
  ir_if_else(
      b, has_saved,
      [&]() {
        ir_for(b, b.ci64(0), b.mul(n, n), [&](mj::Value idx) {
          ir_store_d(b, ir_load_d(b, qr_in, idx), qr_buf, idx, tag_s);
        });
        ir_for(b, b.ci64(0), n, [&](mj::Value i) {
          ir_store_d(b, ir_load_d(b, tau_in, i), tau_buf, i, tag_s);
        });
      },
      [&]() {
        ir_for(b, b.ci64(0), n, [&](mj::Value c) {
          ir_for(b, b.ci64(0), n, [&](mj::Value r) {
            ir_store_d(b, ir_load_d(b, a_ptr, ir_idx2d(b, r, c, lda)), qr_buf,
                       ir_idx2d(b, r, c, n), tag_s);
          });
        });
        emit_geqrf_inplace(b, n, n, qr_buf, n, tau_buf, tag_s);
      });

  ir_for(b, b.ci64(0), n, [&](mj::Value i) {
    const mj::Value rii = ir_load_d(b, qr_buf, ir_idx2d(b, i, i, n), tag_s);
    b.trap_if(ir_is_not_finite(b, rii), 1);
    b.trap_if(b.cmp(mj::Cond::Eq, rii, b.cf64(0.0)), 1);
  });

  ir_for(b, b.ci64(0), k, [&](mj::Value col) {
    // Solve R^T * z = g
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      const mj::Value s = ir_fold(
          b, b.ci64(0), i, ir_load_d(b, g_ptr, ir_idx2d(b, i, col, ldg)),
          [&](mj::Value c, mj::Value acc) {
            const mj::Value rci =
                ir_load_d(b, qr_buf, ir_idx2d(b, c, i, n), tag_s);
            const mj::Value zc = ir_load_d(b, z_buf, c, tag_s);
            return b.sub(acc, b.mul(rci, zc));
          });
      const mj::Value rii = ir_load_d(b, qr_buf, ir_idx2d(b, i, i, n), tag_s);
      ir_store_d(b, b.div(s, rii), z_buf, i, tag_s);
    });
    // Apply Q = H_0 ... H_{n-1}
    ir_for_rev(b, b.ci64(0), n, [&](mj::Value j) {
      const mj::Value tau_j = ir_load_d(b, tau_buf, j, tag_s);
      ir_if(b, b.cmp(mj::Cond::Ne, tau_j, b.cf64(0.0)), [&]() {
        const mj::Value j1 = b.add(j, b.ci64(1));
        const mj::Value dot =
            ir_fold(b, j1, n, ir_load_d(b, z_buf, j, tag_s),
                    [&](mj::Value i, mj::Value acc) {
                      const mj::Value vi =
                          ir_load_d(b, qr_buf, ir_idx2d(b, i, j, n), tag_s);
                      const mj::Value zi = ir_load_d(b, z_buf, i, tag_s);
                      return b.add(acc, b.mul(vi, zi));
                    });
        const mj::Value s = b.mul(tau_j, dot);
        ir_store_d(b, b.sub(ir_load_d(b, z_buf, j, tag_s), s), z_buf, j, tag_s);
        ir_for(b, j1, n, [&](mj::Value i) {
          const mj::Value vi =
              ir_load_d(b, qr_buf, ir_idx2d(b, i, j, n), tag_s);
          ir_store_d(b, b.sub(ir_load_d(b, z_buf, i, tag_s), b.mul(s, vi)),
                     z_buf, i, tag_s);
        });
      });
    });
    ir_if(b, dvd_var, [&]() {
      ir_for(b, b.ci64(0), n, [&](mj::Value r) {
        const mj::Value idx = ir_idx2d(b, r, col, ld_ab);
        const mj::Value zr = ir_load_d(b, z_buf, r, tag_s);
        ir_store_d(b, b.add(ir_load_d(b, ab_ptr, idx), zr), ab_ptr, idx);
      });
    });
    ir_if(b, div_var, [&]() {
      ir_for(b, b.ci64(0), n, [&](mj::Value c) {
        const mj::Value xc = ir_load_d(b, x_ptr, ir_idx2d(b, c, col, ldx));
        ir_for(b, b.ci64(0), n, [&](mj::Value r) {
          const mj::Value zr = ir_load_d(b, z_buf, r, tag_s);
          const mj::Value idx = ir_idx2d(b, r, c, ld_aa);
          ir_store_d(b, b.sub(ir_load_d(b, aa_ptr, idx), b.mul(zr, xc)), aa_ptr,
                     idx);
        });
      });
    });
  });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_mnc_fwd_gen(const mj::Target& target, mj::Code& code,
                       std::string* err) {
  mj::Function fn;
  const mj::Sig sig{mj::Type::I32, {mj::Type::I64}, 0b1};
  mj::Builder b(fn, target.f64_lanes(), sig);
  const mj::Value p = b.arg(0);
  const mj::Value n = b.load(mj::Type::I64, p, 0);
  const mj::Value y_ptr = b.load(mj::Type::I64, p, 8);
  const mj::Value mu_ptr = b.load(mj::Type::I64, p, 16);
  const mj::Value l_ptr = b.load(mj::Type::I64, p, 24);
  const mj::Value scratch = b.load(mj::Type::I64, p, 32);
  const mj::Value out_quad = b.load(mj::Type::I64, p, 40);
  const mj::Value flags = b.load(mj::Type::I32, p, 48);

  const mj::MemTag tag_s{/*alias=*/15, false, false};
  const mj::Value h_buf = b.alloca_(kMaxDim * 8, 16);
  const mj::Value s_buf = b.alloca_(kMaxDim * 8, 16);
  const mj::Value inv_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);

  ir_for(b, b.ci64(0), n, [&](mj::Value i) {
    // Subnormal or non-finite L diagonals diverge between division and
    // LAPACK reciprocal-first solve (e.g. 0 * (1 / 1e-310) = NaN).
    const mj::Value lii = ir_load_d(b, l_ptr, ir_idx2d(b, i, i, n));
    b.trap_if(b.bor(ir_is_not_finite(b, lii),
                    b.cmp(mj::Cond::Lt, lii, b.cf64(1e-300))),
              1);
    ir_store_d(b, b.sub(ir_load_d(b, y_ptr, i), ir_load_d(b, mu_ptr, i)), h_buf,
               i, tag_s);
  });
  emit_fwd_sub_gen(b, n, l_ptr, h_buf, tag_s);

  const mj::Value quad =
      ir_fold(b, b.ci64(0), n, b.cf64(0.0), [&](mj::Value i, mj::Value acc) {
        const mj::Value hi = ir_load_d(b, h_buf, i, tag_s);
        return b.add(acc, b.mul(hi, hi));
      });
  b.store(b.mul(b.cf64(-0.5), quad), out_quad, 0);

  ir_if(b, b.band(flags, b.ci32(8)), [&]() {
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      ir_store_d(b, ir_load_d(b, h_buf, i, tag_s), s_buf, i, tag_s);
    });
    emit_bwd_sub_lt_gen(b, n, l_ptr, s_buf, tag_s);

    const mj::Value m0 = b.band(flags, b.ci32(1));
    const mj::Value m1 = b.band(flags, b.ci32(2));
    const mj::Value m2 = b.band(flags, b.ci32(4));
    const mj::Value zero = b.cf64(0.0);
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      const mj::Value si = ir_load_d(b, s_buf, i, tag_s);
      ir_store_d(b, b.select(m0, b.neg(si), zero), scratch, i);
      ir_store_d(b, b.select(m1, si, zero), scratch, b.add(n, i));
    });
    const mj::Value base2 = ir_ptr_off(b, scratch, b.shl(n, b.ci64(1)));
    ir_if_else(
        b, m2,
        [&]() {
          ir_for(b, b.ci64(0), n, [&](mj::Value c) {
            ir_for(b, b.ci64(0), n, [&](mj::Value r) {
              ir_store_d(b,
                         b.select(b.cmp(mj::Cond::Eq, r, c), b.cf64(1.0), zero),
                         inv_buf, ir_idx2d(b, r, c, n), tag_s);
            });
            // Forward-solve L * inv_buf[:, c] = e_c
            const mj::Value col_ptr = ir_ptr_off(b, inv_buf, b.mul(c, n));
            emit_fwd_sub_gen(b, n, l_ptr, col_ptr, tag_s);
          });
          ir_for(b, b.ci64(0), n, [&](mj::Value c) {
            const mj::Value hc = ir_load_d(b, h_buf, c, tag_s);
            ir_for(b, b.ci64(0), n, [&](mj::Value r) {
              const mj::Value sr = ir_load_d(b, s_buf, r, tag_s);
              const mj::Value inv_cr =
                  ir_load_d(b, inv_buf, ir_idx2d(b, c, r, n), tag_s);
              const mj::Value pv = b.sub(b.mul(sr, hc), inv_cr);
              b.trap_if(ir_is_not_finite(b, pv), 1);
              ir_store_d(b, pv, base2, ir_idx2d(b, r, c, n));
            });
          });
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            b.trap_if(ir_is_not_finite(b, ir_load_d(b, s_buf, i, tag_s)), 1);
          });
        },
        [&]() {
          ir_for(b, b.ci64(0), b.mul(n, n),
                 [&](mj::Value idx) { ir_store_d(b, zero, base2, idx); });
        });
  });

  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

// ---- Process-once fork-safe initialization --------------------------------

template <typename FnPtr>
bool install_one(SmallKernels* sk, const mj::Code& code, FnPtr& dst,
                 std::string* err) {
  mj::OwnedExecMem owned;
  if (!owned.install(code, err)) return false;
  sk->info.max_spills = std::max(sk->info.max_spills, code.spills);
  sk->info.total_code_bytes += code.bytes.size();
  sk->info.num_kernels += 1;
  dst = owned.entry_as<FnPtr>();
  sk->mems.push_back(std::move(owned));
  return true;
}

inline const SmallKernels* get_kernels() noexcept {
  return g_cache.get_or_init([](uint64_t, SmallKernels& sk) -> bool {
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;

    sk.mems.reserve(44);
    sk.info.available = true;
    sk.info.lanes = target.f64_lanes();
    sk.info.has_fma = target.has_fma;
    sk.info.max_spills = 0;
    sk.info.target_name = target.name();

    mj::Code c;
    std::string err;
    for (int n = 1; n <= 4; ++n) {
      if (!build_potrf_small(target, n, c, &err) ||
          !install_one(&sk, c, sk.potrf[n], &err) ||
          !build_spd_solve_left_fwd_small(target, n, c, &err) ||
          !install_one(&sk, c, sk.spd_l_fwd[n], &err) ||
          !build_spd_solve_right_fwd_small(target, n, c, &err) ||
          !install_one(&sk, c, sk.spd_r_fwd[n], &err) ||
          !build_spd_solve_left_bwd_small(target, n, c, &err) ||
          !install_one(&sk, c, sk.spd_l_bwd[n], &err) ||
          !build_spd_solve_right_bwd_small(target, n, c, &err) ||
          !install_one(&sk, c, sk.spd_r_bwd[n], &err) ||
          !build_qr_solve_fwd_small(target, n, c, &err) ||
          !install_one(&sk, c, sk.qr_fwd[n], &err) ||
          !build_qr_solve_bwd_small(target, n, c, &err) ||
          !install_one(&sk, c, sk.qr_bwd[n], &err) ||
          !build_mnc_fwd_small(target, n, c, &err) ||
          !install_one(&sk, c, sk.mnc_fwd[n], &err)) {
        return false;
      }
    }

    if (!build_potrf_gen(target, c, &err) ||
        !install_one(&sk, c, sk.potrf_gen, &err) ||
        !build_chol_bwd_gen(target, c, &err) ||
        !install_one(&sk, c, sk.chol_bwd_gen, &err) ||
        !build_spd_fwd_gen(target, true, c, &err) ||
        !install_one(&sk, c, sk.spd_l_fwd_gen, &err) ||
        !build_spd_fwd_gen(target, false, c, &err) ||
        !install_one(&sk, c, sk.spd_r_fwd_gen, &err) ||
        !build_spd_bwd_gen(target, true, c, &err) ||
        !install_one(&sk, c, sk.spd_l_bwd_gen, &err) ||
        !build_spd_bwd_gen(target, false, c, &err) ||
        !install_one(&sk, c, sk.spd_r_bwd_gen, &err) ||
        !build_trsm_gen(target, c, &err) ||
        !install_one(&sk, c, sk.trsm_gen, &err) ||
        !build_geqrf_gen(target, c, &err) ||
        !install_one(&sk, c, sk.geqrf_gen, &err) ||
        !build_orgqr_gen(target, c, &err) ||
        !install_one(&sk, c, sk.orgqr_gen, &err) ||
        !build_qr_fwd_gen(target, c, &err) ||
        !install_one(&sk, c, sk.qr_fwd_gen, &err) ||
        !build_qr_bwd_gen(target, c, &err) ||
        !install_one(&sk, c, sk.qr_bwd_gen, &err) ||
        !build_mnc_fwd_gen(target, c, &err) ||
        !install_one(&sk, c, sk.mnc_fwd_gen, &err)) {
      return false;
    }
    return true;
  });
}

#else

struct SmallKernels {};
inline const SmallKernels* get_kernels() noexcept { return nullptr; }

#endif  // VECLIFT_SMALL_LINALG_BACKEND

}  // namespace

// ---- Public API -----------------------------------------------------------

bool active() noexcept { return get_kernels() != nullptr; }

Info info() noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  const SmallKernels* sk = get_kernels();
  if (sk) return sk->info;
#endif
  return Info{};
}

bool can_handle(int64_t n) noexcept {
  return n >= 1 && n <= kMaxDim && active();
}

int potrf_lower(int64_t n, const double* a, int64_t lda, double* l, int64_t ldl,
                double sym_tol) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (n < 1 || n > kMaxDim || !a || !l || lda < n || ldl < n) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  if (n <= 4 && lda == n && ldl == n) return sk->potrf[n](a, l, sym_tol);
  const GenPotrfArgs args{n, a, lda, l, ldl, sym_tol};
  return sk->potrf_gen(&args);
#else
  (void)n;
  (void)a;
  (void)lda;
  (void)l;
  (void)ldl;
  (void)sym_tol;
  return -1;
#endif
}

int chol_bwd(int64_t n, const double* l, int64_t ldl, const double* out_adj,
             int64_t ld_out, double* in_adj, int64_t ld_in) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (n < 1 || n > kMaxDim || !l || !out_adj || !in_adj || ldl < n ||
      ld_out < n || ld_in < n)
    return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  const GenCholBwdArgs args{n, l, ldl, out_adj, ld_out, in_adj, ld_in};
  return sk->chol_bwd_gen(&args);
#else
  (void)n;
  (void)l;
  (void)ldl;
  (void)out_adj;
  (void)ld_out;
  (void)in_adj;
  (void)ld_in;
  return -1;
#endif
}

int spd_solve_left_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* b, int64_t ldb, double* x, int64_t ldx,
                       double sym_tol) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (n < 1 || n > kMaxDim || k <= 0 || !a || !b || !x || lda < n || ldb < n ||
      ldx < n)
    return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  if (n <= 4 && lda == n && ldb == n && ldx == n)
    return sk->spd_l_fwd[n](k, a, b, x, sym_tol);
  const GenSpdFwdArgs args{n, k, a, lda, b, ldb, x, ldx, sym_tol};
  return sk->spd_l_fwd_gen(&args);
#else
  (void)n;
  (void)k;
  (void)a;
  (void)lda;
  (void)b;
  (void)ldb;
  (void)x;
  (void)ldx;
  (void)sym_tol;
  return -1;
#endif
}

int spd_solve_right_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* b, int64_t ldb, double* x, int64_t ldx,
                        double sym_tol) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (n < 1 || n > kMaxDim || k <= 0 || !a || !b || !x || lda < n || ldb < k ||
      ldx < k)
    return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  if (n <= 4 && lda == n && ldb == k && ldx == k)
    return sk->spd_r_fwd[n](k, a, b, x, sym_tol);
  const GenSpdFwdArgs args{n, k, a, lda, b, ldb, x, ldx, sym_tol};
  return sk->spd_r_fwd_gen(&args);
#else
  (void)n;
  (void)k;
  (void)a;
  (void)lda;
  (void)b;
  (void)ldb;
  (void)x;
  (void)ldx;
  (void)sym_tol;
  return -1;
#endif
}

int spd_solve_left_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* x, int64_t ldx, const double* g,
                       int64_t ldg, bool divisor_var, bool dividend_var,
                       double* adj_a, int64_t ld_aa, double* adj_b,
                       int64_t ld_ab) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (!divisor_var && !dividend_var) return 0;
  if (n < 1 || n > kMaxDim || k < 0 || !a || !g || lda < n || ldg < n)
    return -1;
  if (divisor_var && (!adj_a || !x || ld_aa < n || ldx < n)) return -1;
  if (dividend_var && (!adj_b || ld_ab < n)) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  const int32_t flags = (divisor_var ? 1 : 0) | (dividend_var ? 2 : 0);
  if (n <= 4 && lda == n && (!divisor_var || (ldx == n && ld_aa == n)) &&
      ldg == n && (!dividend_var || ld_ab == n)) {
    return sk->spd_l_bwd[n](k, a, x, g, adj_a, adj_b, flags);
  }
  const GenSpdBwdArgs args{n,   k,     a,     lda,   x,     ldx,  g,
                           ldg, adj_a, ld_aa, adj_b, ld_ab, flags};
  return sk->spd_l_bwd_gen(&args);
#else
  (void)n;
  (void)k;
  (void)a;
  (void)lda;
  (void)x;
  (void)ldx;
  (void)g;
  (void)ldg;
  (void)divisor_var;
  (void)dividend_var;
  (void)adj_a;
  (void)ld_aa;
  (void)adj_b;
  (void)ld_ab;
  return -1;
#endif
}

int spd_solve_right_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* x, int64_t ldx, const double* g,
                        int64_t ldg, bool divisor_var, bool dividend_var,
                        double* adj_a, int64_t ld_aa, double* adj_b,
                        int64_t ld_ab) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (!divisor_var && !dividend_var) return 0;
  if (n < 1 || n > kMaxDim || k < 0 || !a || !g || lda < n || ldg < k)
    return -1;
  if (divisor_var && (!adj_a || !x || ld_aa < n || ldx < k)) return -1;
  if (dividend_var && (!adj_b || ld_ab < k)) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  const int32_t flags = (divisor_var ? 1 : 0) | (dividend_var ? 2 : 0);
  if (n <= 4 && lda == n && (!divisor_var || (ldx == k && ld_aa == n)) &&
      ldg == k && (!dividend_var || ld_ab == k)) {
    return sk->spd_r_bwd[n](k, a, x, g, adj_a, adj_b, flags);
  }
  const GenSpdBwdArgs args{n,   k,     a,     lda,   x,     ldx,  g,
                           ldg, adj_a, ld_aa, adj_b, ld_ab, flags};
  return sk->spd_r_bwd_gen(&args);
#else
  (void)n;
  (void)k;
  (void)a;
  (void)lda;
  (void)x;
  (void)ldx;
  (void)g;
  (void)ldg;
  (void)divisor_var;
  (void)dividend_var;
  (void)adj_a;
  (void)ld_aa;
  (void)adj_b;
  (void)ld_ab;
  return -1;
#endif
}

int trsm(bool left, bool lower, bool trans, bool unit, int64_t n, int64_t k,
         const double* a, int64_t lda, double* b, int64_t ldb) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (n < 1 || n > kMaxDim || k < 0 || !a || !b || lda < n ||
      ldb < (left ? n : k))
    return -1;
  if (k == 0) return 0;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  const int32_t flags =
      (left ? 1 : 0) | (lower ? 2 : 0) | (trans ? 4 : 0) | (unit ? 8 : 0);
  const GenTrsmArgs args{n, k, flags, a, lda, b, ldb};
  return sk->trsm_gen(&args);
#else
  (void)left;
  (void)lower;
  (void)trans;
  (void)unit;
  (void)n;
  (void)k;
  (void)a;
  (void)lda;
  (void)b;
  (void)ldb;
  return -1;
#endif
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (m < n || n < 1 || n > kMaxDim || !a || !tau || lda < m) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  const GenGeqrfArgs args{m, n, a, lda, tau};
  return sk->geqrf_gen(&args);
#else
  (void)m;
  (void)n;
  (void)a;
  (void)lda;
  (void)tau;
  return -1;
#endif
}

int orgqr(int64_t m, int64_t n, double* a, int64_t lda,
          const double* tau) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (m < n || n < 1 || n > kMaxDim || !a || !tau || lda < m) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  const GenOrgqrArgs args{m, n, a, lda, tau};
  return sk->orgqr_gen(&args);
#else
  (void)m;
  (void)n;
  (void)a;
  (void)lda;
  (void)tau;
  return -1;
#endif
}

int qr_solve_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* b, int64_t ldb, double* x, int64_t ldx,
                 double* qr_out, double* tau_out) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (n < 1 || n > kMaxDim || k < 0 || !a || !b || !x || lda < n || ldb < n ||
      ldx < n)
    return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  double* q_dst = (qr_out && tau_out) ? qr_out : nullptr;
  double* t_dst = (qr_out && tau_out) ? tau_out : nullptr;
  if (n <= 4 && lda == n && ldb == n && ldx == n)
    return sk->qr_fwd[n](k, a, b, x, q_dst, t_dst);
  const GenQrFwdArgs args{n, k, a, lda, b, ldb, x, ldx, q_dst, t_dst};
  return sk->qr_fwd_gen(&args);
#else
  (void)n;
  (void)k;
  (void)a;
  (void)lda;
  (void)b;
  (void)ldb;
  (void)x;
  (void)ldx;
  (void)qr_out;
  (void)tau_out;
  return -1;
#endif
}

int qr_solve_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* x, int64_t ldx, const double* g, int64_t ldg,
                 const double* qr_in, const double* tau_in, bool divisor_var,
                 bool dividend_var, double* adj_a, int64_t ld_aa, double* adj_b,
                 int64_t ld_ab) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (!divisor_var && !dividend_var) return 0;
  if (n < 1 || n > kMaxDim || k < 0 || !a || !g || lda < n || ldg < n)
    return -1;
  if (divisor_var && (!adj_a || !x || ld_aa < n || ldx < n)) return -1;
  if (dividend_var && (!adj_b || ld_ab < n)) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  const double* q_src = (qr_in && tau_in) ? qr_in : nullptr;
  const double* t_src = (qr_in && tau_in) ? tau_in : nullptr;
  const int32_t flags = (divisor_var ? 1 : 0) | (dividend_var ? 2 : 0);
  if (n <= 4 && lda == n && (!divisor_var || (ldx == n && ld_aa == n)) &&
      ldg == n && (!dividend_var || ld_ab == n)) {
    return sk->qr_bwd[n](k, a, x, g, q_src, t_src, adj_a, adj_b, flags);
  }
  const GenQrBwdArgs args{n,     k,     a,     lda,   x,     ldx,   g,    ldg,
                          q_src, t_src, adj_a, ld_aa, adj_b, ld_ab, flags};
  return sk->qr_bwd_gen(&args);
#else
  (void)n;
  (void)k;
  (void)a;
  (void)lda;
  (void)x;
  (void)ldx;
  (void)g;
  (void)ldg;
  (void)qr_in;
  (void)tau_in;
  (void)divisor_var;
  (void)dividend_var;
  (void)adj_a;
  (void)ld_aa;
  (void)adj_b;
  (void)ld_ab;
  return -1;
#endif
}

int mnc_fwd(int64_t n, const double* y, const double* mu, const double* l,
            unsigned mask, bool propto, bool record, double* scratch,
            double* out_logp) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (n < 1 || n > kMaxDim || !y || !mu || !l || !out_logp) return -1;
  if (record && !scratch) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  double logp = propto ? 0.0 : kNegLogSqrtTwoPi * static_cast<double>(n);
  if (propto && mask == 0) {
    *out_logp = logp;
    return 0;
  }
  double quad = 0.0;
  const int32_t flags = static_cast<int32_t>((mask & 7u) | (record ? 8u : 0u));
  // If !record, we don't need partials; only compute log_det when needed.
  const int rc =
      (n <= 4) ? sk->mnc_fwd[n](y, mu, l, scratch, &quad, flags) : [&]() {
        const GenMncArgs args{n, y, mu, l, scratch, &quad, flags};
        return sk->mnc_fwd_gen(&args);
      }();
  if (rc != 0) return rc;
  if (!propto || (mask & 4u)) {
    double log_det = 0.0;
    for (int64_t i = 0; i < n; ++i) log_det += std::log(l[i + i * n]);
    logp -= log_det;
  }
  logp += quad;
  if ((mask & 4u) && !std::isfinite(logp)) return 1;
  *out_logp = logp;
  return 0;
#else
  (void)n;
  (void)y;
  (void)mu;
  (void)l;
  (void)mask;
  (void)propto;
  (void)record;
  (void)scratch;
  (void)out_logp;
  return -1;
#endif
}

}  // namespace small
}  // namespace blas
}  // namespace veclift
