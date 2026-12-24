// Register-resident (n = 1..4) and stack-scratch (n = 5..16) veclift-JIT
// pure small-matrix linear algebra micro-kernels.
//
// Zero external dependencies, zero heap scratch, zero std::call_once / mutexes
// / thread_local destructors. All 22 kernels are compiled once per fork epoch
// and packed into a single OwnedExecSlab.
#include "veclift/blas.hpp"

#include <cstdint>
#include <string>
#include <utility>

#if !defined(__EMSCRIPTEN__) && !defined(__wasm__) &&                     \
    ((defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
      defined(_M_X64)))
#define VECLIFT_SMALL_LINALG_BACKEND 1
#include "veclift/cache.hpp"
#include "veclift/small_linalg_ir.hpp"
#endif

namespace veclift {
namespace blas {
namespace small {

namespace {

#ifdef VECLIFT_SMALL_LINALG_BACKEND

namespace mj = ::veclift;
using namespace veclift::blas::small_ir;

using PotrfSmallFn = int (*)(const double* a, double* l, double sym_tol);
using SpdSolveSmallFwdFn = int (*)(int64_t k, const double* a, const double* b,
                                   double* x, double sym_tol);
using QrSolveSmallFwdFn = int (*)(int64_t k, const double* a, const double* b,
                                  double* x, double* qr_out, double* tau_out);

struct GenSpdFwdArgs {
  int64_t n, k;
  const double* a;
  int64_t lda;
  const double* b;
  int64_t ldb;
  double* x;
  int64_t ldx;
  double sym_tol;
};
using SpdFwdGenFn = int (*)(const GenSpdFwdArgs*);

struct GenTrsmArgs {
  int64_t n, k;
  int32_t flags;  // bit0=left, bit1=lower, bit2=trans, bit3=unit
  const double* a;
  int64_t lda;
  double* b;
  int64_t ldb;
};
using TrsmGenFn = int (*)(const GenTrsmArgs*);

struct GenQrPartArgs {
  int64_t m, n;
  double* a;
  int64_t lda;
  double* tau;
};
struct GenOrgqrArgs {
  int64_t m, n;
  double* a;
  int64_t lda;
  const double* tau;
};
using GeqrfGenFn = int (*)(const GenQrPartArgs*);
using OrgqrGenFn = int (*)(const GenOrgqrArgs*);

struct GenQrFwdArgs {
  int64_t n, k;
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

struct SmallKernels {
  mj::OwnedExecSlab slab;

  SmallKernels() = default;
  SmallKernels(const SmallKernels&) = delete;
  SmallKernels& operator=(const SmallKernels&) = delete;

  PotrfSmallFn potrf[5] = {};
  SpdSolveSmallFwdFn spd_l_fwd[5] = {};
  SpdSolveSmallFwdFn spd_r_fwd[5] = {};
  QrSolveSmallFwdFn qr_fwd[5] = {};

  SpdFwdGenFn spd_l_fwd_gen = nullptr;
  SpdFwdGenFn spd_r_fwd_gen = nullptr;
  TrsmGenFn trsm_gen = nullptr;
  GeqrfGenFn geqrf_gen = nullptr;
  OrgqrGenFn orgqr_gen = nullptr;
  QrFwdGenFn qr_fwd_gen = nullptr;

  Info info{};
};

mj::OnceCache<SmallKernels> g_cache;

bool build_potrf_small(const mj::Target& target, int n, mj::Code& code,
                       std::string* err) {
  mj::Function fn;
  mj::Builder b(
      fn, target.f64_lanes(),
      {mj::Type::I32, {mj::Type::I64, mj::Type::I64, mj::Type::F64}, 0b011});
  RegMat L{};
  emit_potrf_regs(b, n, b.arg(0), true, b.arg(2), L);
  mj::Value max_v = L.v[0][0], min_v = L.v[0][0];
  for (int j = 1; j < n; ++j) {
    max_v = ir_max2(b, max_v, L.v[j][j]);
    min_v = ir_min2(b, L.v[j][j], min_v);
  }
  emit_diag_cond_trap(b, min_v, max_v, 1e-2);
  const mj::Value zero = b.cf64(0.0);
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < n; ++r)
      b.store(r >= c ? L.v[r][c] : zero, b.arg(1), (r + c * n) * 8);
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_solve_fwd_small(const mj::Target& target, int n, bool left,
                               mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  mj::Builder b(fn, lanes,
                {mj::Type::I32,
                 {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                  mj::Type::F64},
                 0b01110});
  const mj::Value k = b.arg(0), a_ptr = b.arg(1), b_ptr = b.arg(2),
                  x_ptr = b.arg(3), sym_tol = b.arg(4);
  RegMat L{};
  emit_potrf_regs(b, n, a_ptr, true, sym_tol, L);
  const StaticLoops sl{n};

  auto scalar_solve = [&](mj::Value outer, bool is_left) {
    RegVec v{};
    for (int i = 0; i < n; ++i) {
      const mj::Value idx =
          is_left ? b.add(outer, b.ci64(i)) : b.add(outer, b.mul(b.ci64(i), k));
      v.v[i] = ir_load_d(b, b_ptr, idx);
    }
    emit_tri_sub(b, sl, L, v, /*lower=*/true, /*trans=*/false);
    emit_tri_sub(b, sl, L, v, /*lower=*/true, /*trans=*/true);
    for (int i = 0; i < n; ++i) {
      const mj::Value idx =
          is_left ? b.add(outer, b.ci64(i)) : b.add(outer, b.mul(b.ci64(i), k));
      ir_store_d(b, v.v[i], x_ptr, idx);
    }
  };

  if (left) {
    const mj::Value n_v = b.ci64(n);
    ir_for(b, b.ci64(0), k,
           [&](mj::Value j) { scalar_solve(b.mul(j, n_v), true); });
  } else {
    emit_vec_and_tail_loop(
        b, k, lanes,
        [&](mj::Value rv, mj::Value) {
          RegMat Lv{};
          for (int c = 0; c < n; ++c)
            for (int r = c; r < n; ++r) Lv.v[r][c] = b.splat(L.v[r][c]);
          RegVec bv{}, xv{};
          for (int c = 0; c < n; ++c)
            bv.v[c] = b.load_idx(mj::Type::F64V, b_ptr,
                                 b.add(rv, b.mul(b.ci64(c), k)), 3);
          emit_spd_right_vec_regs(b, n, Lv, bv, xv);
          for (int c = 0; c < n; ++c)
            b.store_idx(xv.v[c], x_ptr, b.add(rv, b.mul(b.ci64(c), k)), 3);
        },
        [&](mj::Value rs) { scalar_solve(rs, false); });
  }
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_qr_solve_fwd_small(const mj::Target& target, int n, mj::Code& code,
                              std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(),
                {mj::Type::I32,
                 {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                  mj::Type::I64, mj::Type::I64},
                 0b111110});
  const mj::Value k = b.arg(0), a_ptr = b.arg(1), b_ptr = b.arg(2),
                  x_ptr = b.arg(3), qr_out = b.arg(4), tau_out = b.arg(5);
  RegMat A{};
  RegVec tau{};
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < n; ++r)
      A.v[r][c] = b.load(mj::Type::F64, a_ptr, (r + c * n) * 8);
  emit_qr_regs(b, n, A, tau);

  mj::Value max_v = b.abs(A.v[0][0]), min_v = max_v;
  for (int j = 1; j < n; ++j) {
    const mj::Value d = b.abs(A.v[j][j]);
    max_v = ir_max2(b, max_v, d);
    min_v = ir_min2(b, d, min_v);
  }
  emit_diag_cond_trap(b, min_v, max_v, 1e-4);

  ir_if(b,
        b.band(b.cmp(mj::Cond::Ne, qr_out, b.ci64(0)),
               b.cmp(mj::Cond::Ne, tau_out, b.ci64(0))),
        [&]() {
          for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r)
              b.store(A.v[r][c], qr_out, (r + c * n) * 8);
          for (int j = 0; j < n; ++j) b.store(tau.v[j], tau_out, j * 8);
        });

  const StaticLoops sl{n};
  const mj::Value n_v = b.ci64(n);
  ir_for(b, b.ci64(0), k, [&](mj::Value col) {
    const mj::Value off = b.mul(col, n_v);
    RegVec w{};
    for (int r = 0; r < n; ++r)
      w.v[r] = ir_load_d(b, b_ptr, b.add(off, b.ci64(r)));
    for (int j = 0; j < n - 1; ++j)
      emit_apply_reflector_regs(b, n, j, A, tau.v[j], w);
    emit_tri_sub(b, sl, A, w, /*lower=*/false, /*trans=*/false);
    for (int r = 0; r < n; ++r)
      ir_store_d(b, w.v[r], x_ptr, b.add(off, b.ci64(r)));
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_fwd_gen(const mj::Target& target, bool left, mj::Code& code,
                       std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  mj::Builder b(fn, lanes, {mj::Type::I32, {mj::Type::I64}, 0b1});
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

  const mj::MemTag tag_s = scratch_tag();
  const mj::Value l_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value v_buf = b.alloca_(kMaxDim * 8, 16);
  const DynLoops dl{n};
  StackMat A{a_ptr, lda, {}};
  StackMat L{l_buf, n, tag_s};
  StackVec V{v_buf, tag_s};
  emit_potrf(b, dl, A, L, true, sym_tol);

  auto scalar_step = [&](mj::Value outer, bool is_left) {
    auto b_idx = [&](mj::Value i) {
      return is_left ? ir_idx2d(b, i, outer, ldb) : ir_idx2d(b, outer, i, ldb);
    };
    auto x_idx = [&](mj::Value i) {
      return is_left ? ir_idx2d(b, i, outer, ldx) : ir_idx2d(b, outer, i, ldx);
    };
    ir_for(b, b.ci64(0), n,
           [&](mj::Value i) { V.store(b, i, ir_load_d(b, b_ptr, b_idx(i))); });
    emit_tri_sub(b, dl, L, V, /*lower=*/true, /*trans=*/false);
    emit_tri_sub(b, dl, L, V, /*lower=*/true, /*trans=*/true);
    ir_for(b, b.ci64(0), n,
           [&](mj::Value i) { ir_store_d(b, V.load(b, i), x_ptr, x_idx(i)); });
  };

  if (left) {
    ir_for(b, b.ci64(0), k, [&](mj::Value j) { scalar_step(j, true); });
  } else {
    const mj::Value yv_buf =
        b.alloca_(static_cast<uint32_t>(kMaxDim * lanes * 8), 16);
    emit_vec_and_tail_loop(
        b, k, lanes,
        [&](mj::Value rv, mj::Value lanes_v) {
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
        },
        [&](mj::Value rs) { scalar_step(rs, false); });
  }
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_trsm_gen(const mj::Target& target, mj::Code& code,
                    std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(), {mj::Type::I32, {mj::Type::I64}, 0b1});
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

  ir_if(b, b.bxor(unit, b.ci32(8)), [&]() {
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      const mj::Value d = ir_load_d(b, a_ptr, ir_idx2d(b, i, i, lda));
      b.trap_if(ir_is_not_finite(b, d), 1);
      b.trap_if(b.cmp(mj::Cond::Lt, b.abs(d), b.cf64(1e-300)), 1);
    });
  });

  const mj::MemTag tag_s = scratch_tag();
  const mj::Value v_buf = b.alloca_(kMaxDim * 8, 16);
  const mj::Value eff_lower_left =
      b.cmp(mj::Cond::Ne, b.cmp(mj::Cond::Ne, lower, b.ci32(0)),
            b.cmp(mj::Cond::Ne, trans, b.ci32(0)));

  auto read_a = [&](mj::Value r, mj::Value c) -> mj::Value {
    return ir_load_d(
        b, a_ptr,
        ir_idx2d(b, b.select(trans, c, r), b.select(trans, r, c), lda));
  };
  auto emit_sub_loop = [&](bool forward, bool trans_a_read) {
    auto body = [&](mj::Value i) {
      const mj::Value start = forward ? b.ci64(0) : b.add(i, b.ci64(1));
      const mj::Value end = forward ? i : n;
      const mj::Value s = ir_fold(
          b, start, end, ir_load_d(b, v_buf, i, tag_s),
          [&](mj::Value q, mj::Value acc) {
            const mj::Value a = trans_a_read ? read_a(q, i) : read_a(i, q);
            return b.sub(acc, b.mul(a, ir_load_d(b, v_buf, q, tag_s)));
          });
      ir_store_d(b, b.div(s, b.select(unit, b.cf64(1.0), read_a(i, i))), v_buf,
                 i, tag_s);
    };
    if (forward)
      ir_for(b, b.ci64(0), n, body);
    else
      ir_for_rev(b, b.ci64(0), n, body);
  };
  auto emit_side = [&](bool is_left) {
    auto idx_b = [&](mj::Value i, mj::Value ki) {
      return is_left ? ir_idx2d(b, i, ki, ldb) : ir_idx2d(b, ki, i, ldb);
    };
    ir_for(b, b.ci64(0), k, [&](mj::Value ki) {
      ir_for(b, b.ci64(0), n, [&](mj::Value i) {
        ir_store_d(b, ir_load_d(b, b_ptr, idx_b(i, ki)), v_buf, i, tag_s);
      });
      ir_if_else(
          b, eff_lower_left, [&]() { emit_sub_loop(is_left, !is_left); },
          [&]() { emit_sub_loop(!is_left, !is_left); });
      ir_for(b, b.ci64(0), n, [&](mj::Value i) {
        ir_store_d(b, ir_load_d(b, v_buf, i, tag_s), b_ptr, idx_b(i, ki));
      });
    });
  };
  ir_if_else(b, left, [&]() { emit_side(true); }, [&]() { emit_side(false); });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_geqrf_gen(const mj::Target& target, mj::Code& code,
                     std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(), {mj::Type::I32, {mj::Type::I64}, 0b1});
  const mj::Value p = b.arg(0);
  emit_geqrf_inplace(b, b.load(mj::Type::I64, p, 0),
                     b.load(mj::Type::I64, p, 8), b.load(mj::Type::I64, p, 16),
                     b.load(mj::Type::I64, p, 24),
                     b.load(mj::Type::I64, p, 32));
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_orgqr_gen(const mj::Target& target, mj::Code& code,
                     std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(), {mj::Type::I32, {mj::Type::I64}, 0b1});
  const mj::Value p = b.arg(0);
  const mj::Value m = b.load(mj::Type::I64, p, 0);
  const mj::Value n = b.load(mj::Type::I64, p, 8);
  const mj::Value a_ptr = b.load(mj::Type::I64, p, 16);
  const mj::Value lda = b.load(mj::Type::I64, p, 24);
  const mj::Value tau_ptr = b.load(mj::Type::I64, p, 32);

  ir_for_rev(b, b.ci64(0), n, [&](mj::Value j) {
    const mj::Value j1 = b.add(j, b.ci64(1));
    const mj::Value tau_j = ir_load_d(b, tau_ptr, j);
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
  mj::Builder b(fn, target.f64_lanes(), {mj::Type::I32, {mj::Type::I64}, 0b1});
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

  const mj::MemTag tag_s = scratch_tag();
  const mj::Value qr_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value tau_buf = b.alloca_(kMaxDim * 8, 16);
  const mj::Value w_buf = b.alloca_(kMaxDim * 8, 16);
  const DynLoops dl{n};
  StackMat QR{qr_buf, n, tag_s};
  StackVec W{w_buf, tag_s};

  ir_for(b, b.ci64(0), n, [&](mj::Value c) {
    ir_for(b, b.ci64(0), n, [&](mj::Value r) {
      QR.store(b, r, c, ir_load_d(b, a_ptr, ir_idx2d(b, r, c, lda)));
    });
  });
  emit_geqrf_inplace(b, n, n, qr_buf, n, tau_buf);

  ir_for(b, b.ci64(0), n, [&](mj::Value i) {
    const mj::Value rii = QR.load(b, i, i);
    b.trap_if(ir_is_not_finite(b, rii), 1);
    b.trap_if(b.cmp(mj::Cond::Eq, rii, b.cf64(0.0)), 1);
  });
  const mj::Value r0_abs = b.abs(ir_load_d(b, qr_buf, b.ci64(0), tag_s));
  const mj::Value max_r =
      ir_fold(b, b.ci64(1), n, r0_abs, [&](mj::Value i, mj::Value acc) {
        return ir_max2(b, acc, b.abs(QR.load(b, i, i)));
      });
  const mj::Value min_r =
      ir_fold(b, b.ci64(1), n, r0_abs, [&](mj::Value i, mj::Value acc) {
        return ir_min2(b, b.abs(QR.load(b, i, i)), acc);
      });
  emit_diag_cond_trap(b, min_r, max_r, 1e-4);

  ir_if(b,
        b.band(b.cmp(mj::Cond::Ne, qr_out, b.ci64(0)),
               b.cmp(mj::Cond::Ne, tau_out, b.ci64(0))),
        [&]() {
          ir_for(b, b.ci64(0), b.mul(n, n), [&](mj::Value idx) {
            ir_store_d(b, ir_load_d(b, qr_buf, idx, tag_s), qr_out, idx);
          });
          ir_for(b, b.ci64(0), n, [&](mj::Value i) {
            ir_store_d(b, ir_load_d(b, tau_buf, i, tag_s), tau_out, i);
          });
        });

  ir_for(b, b.ci64(0), k, [&](mj::Value col) {
    ir_for(b, b.ci64(0), n, [&](mj::Value r) {
      W.store(b, r, ir_load_d(b, b_ptr, ir_idx2d(b, r, col, ldb)));
    });
    ir_for(b, b.ci64(0), n, [&](mj::Value j) {
      emit_apply_reflector_gen(b, n, j, qr_buf, tau_buf, w_buf, tag_s);
    });
    emit_tri_sub(b, dl, QR, W, /*lower=*/false, /*trans=*/false);
    ir_for(b, b.ci64(0), n, [&](mj::Value r) {
      ir_store_d(b, W.load(b, r), x_ptr, ir_idx2d(b, r, col, ldx));
    });
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

inline const SmallKernels* get_kernels() noexcept {
  return g_cache.get_or_init([](uint64_t, SmallKernels& sk) -> bool {
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;

    sk.info.available = true;
    sk.info.lanes = target.f64_lanes();
    sk.info.has_fma = target.has_fma;
    sk.info.max_spills = 0;
    sk.info.target_name = target.name();

    SmallKernelBatch<SmallKernels> batch;
    batch.codes.reserve(22);
    batch.bindings.reserve(22);
    mj::Code c;
    std::string err;
    for (int n = 1; n <= 4; ++n) {
      if (!build_potrf_small(target, n, c, &err) ||
          !batch.add(std::move(c), &sk, sk.potrf[n]) ||
          !build_spd_solve_fwd_small(target, n, true, c, &err) ||
          !batch.add(std::move(c), &sk, sk.spd_l_fwd[n]) ||
          !build_spd_solve_fwd_small(target, n, false, c, &err) ||
          !batch.add(std::move(c), &sk, sk.spd_r_fwd[n]) ||
          !build_qr_solve_fwd_small(target, n, c, &err) ||
          !batch.add(std::move(c), &sk, sk.qr_fwd[n])) {
        return false;
      }
    }
    if (!build_spd_fwd_gen(target, true, c, &err) ||
        !batch.add(std::move(c), &sk, sk.spd_l_fwd_gen) ||
        !build_spd_fwd_gen(target, false, c, &err) ||
        !batch.add(std::move(c), &sk, sk.spd_r_fwd_gen) ||
        !build_trsm_gen(target, c, &err) ||
        !batch.add(std::move(c), &sk, sk.trsm_gen) ||
        !build_geqrf_gen(target, c, &err) ||
        !batch.add(std::move(c), &sk, sk.geqrf_gen) ||
        !build_orgqr_gen(target, c, &err) ||
        !batch.add(std::move(c), &sk, sk.orgqr_gen) ||
        !build_qr_fwd_gen(target, c, &err) ||
        !batch.add(std::move(c), &sk, sk.qr_fwd_gen)) {
      return false;
    }
    return batch.install(sk, &err);
  });
}

#else

struct SmallKernels {};
inline const SmallKernels* get_kernels() noexcept { return nullptr; }

#endif  // VECLIFT_SMALL_LINALG_BACKEND

}  // namespace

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
  if (n < 1 || n > 4 || !a || !l || lda != n || ldl != n) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  return mj::call_entry(sk->potrf[n], a, l, sym_tol);
#else
  (void)n, (void)a, (void)lda, (void)l, (void)ldl, (void)sym_tol;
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
    return mj::call_entry(sk->spd_l_fwd[n], k, a, b, x, sym_tol);
  const GenSpdFwdArgs args{n, k, a, lda, b, ldb, x, ldx, sym_tol};
  return mj::call_entry(sk->spd_l_fwd_gen, &args);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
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
    return mj::call_entry(sk->spd_r_fwd[n], k, a, b, x, sym_tol);
  const GenSpdFwdArgs args{n, k, a, lda, b, ldb, x, ldx, sym_tol};
  return mj::call_entry(sk->spd_r_fwd_gen, &args);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
  (void)sym_tol;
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
  return mj::call_entry(sk->trsm_gen, &args);
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)n, (void)k;
  (void)a, (void)lda, (void)b, (void)ldb;
  return -1;
#endif
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept {
#ifdef VECLIFT_SMALL_LINALG_BACKEND
  if (m < n || n < 1 || n > kMaxDim || !a || !tau || lda < m) return -1;
  const SmallKernels* sk = get_kernels();
  if (!sk) return -1;
  const GenQrPartArgs args{m, n, a, lda, tau};
  return mj::call_entry(sk->geqrf_gen, &args);
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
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
  return mj::call_entry(sk->orgqr_gen, &args);
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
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
    return mj::call_entry(sk->qr_fwd[n], k, a, b, x, q_dst, t_dst);
  const GenQrFwdArgs args{n, k, a, lda, b, ldb, x, ldx, q_dst, t_dst};
  return mj::call_entry(sk->qr_fwd_gen, &args);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
  (void)qr_out, (void)tau_out;
  return -1;
#endif
}

}  // namespace small
}  // namespace blas
}  // namespace veclift
