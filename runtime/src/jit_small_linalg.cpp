// Stanli small-matrix linear algebra JIT kernels (n = 1..16).
//
// Delegates pure linear algebra primitives (potrf, trsm, geqrf, orgqr,
// spd_solve_*_fwd, qr_solve_fwd) to veclift::blas::small, and keeps Stan-
// specific reverse-mode AD pullbacks and multi_normal_cholesky_lpdf forward
// + partials here so standalone veclift stays Stan-free.
#include <stanli/jit_env.hpp>
#include <stanli/jit_small_linalg.hpp>
#include <stanli/stanli_jit.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

#if defined(STANLI_HAS_JIT) && !defined(__wasm__) && !defined(__EMSCRIPTEN__)
#define STANLI_JIT_SMALL_LINALG_BACKEND 1
#include <veclift/blas.hpp>
#include <veclift/exec.hpp>
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
    defined(_M_X64)
#define STANLI_JIT_SMALL_AD_BACKEND 1
#include <veclift/cache.hpp>
#include <veclift/small_linalg_ir.hpp>
#endif
#endif

namespace stanli {
namespace jit_small_linalg {

namespace {

#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
bool jit_disabled_by_env() noexcept {
  static std::atomic<uint64_t> g_env_cache{0};
  return jit_env::subsystem_disabled(g_env_cache, veclift::epoch_now(),
                                     "STANLI_DISABLE_JIT_SMALL_LINALG",
                                     "STANLI_NO_JIT_SMALL_LINALG");
}
#endif

#ifdef STANLI_JIT_SMALL_AD_BACKEND

constexpr double kNegLogSqrtTwoPi = -0.91893853320467274178032973640562;

namespace mj = ::veclift;
using namespace veclift::blas::small_ir;

using SpdSolveSmallBwdFn = int (*)(int64_t k, const double* a, const double* x,
                                   const double* g, double* adj_a,
                                   double* adj_b, int32_t flags);
using QrSolveSmallBwdFn = int (*)(int64_t k, const double* a, const double* x,
                                  const double* g, const double* qr_in,
                                  const double* tau_in, double* adj_a,
                                  double* adj_b, int32_t flags);
using MncSmallFwdFn = int (*)(const double* y, const double* mu,
                              const double* l, double* scratch,
                              double* out_quad, int32_t flags);

struct GenSpdBwdArgs {
  int64_t n, k;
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

struct GenQrBwdArgs {
  int64_t n, k;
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

struct StanSmallKernels {
  mj::OwnedExecSlab slab;

  StanSmallKernels() = default;
  StanSmallKernels(const StanSmallKernels&) = delete;
  StanSmallKernels& operator=(const StanSmallKernels&) = delete;

  SpdSolveSmallBwdFn spd_l_bwd[5] = {};
  SpdSolveSmallBwdFn spd_r_bwd[5] = {};
  QrSolveSmallBwdFn qr_bwd[5] = {};
  MncSmallFwdFn mnc_fwd[5] = {};

  SpdBwdGenFn spd_l_bwd_gen = nullptr;
  SpdBwdGenFn spd_r_bwd_gen = nullptr;
  QrBwdGenFn qr_bwd_gen = nullptr;

  Info info{};
};

mj::OnceCache<StanSmallKernels> g_stan_cache;

bool build_spd_solve_bwd_small(const mj::Target& target, int n, bool left,
                               mj::Code& code, std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(),
                {mj::Type::I32,
                 {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                  mj::Type::I64, mj::Type::I64, mj::Type::I32},
                 0b0111110});
  const mj::Value k = b.arg(0), a_ptr = b.arg(1), x_ptr = b.arg(2),
                  g_ptr = b.arg(3), aa_ptr = b.arg(4), ab_ptr = b.arg(5),
                  flags = b.arg(6);
  const mj::Value div_var = b.band(flags, b.ci32(1));
  const mj::Value dvd_var = b.band(flags, b.ci32(2));

  RegMat L{};
  emit_potrf_regs(b, n, a_ptr, /*check_sym=*/false, b.cf64(0.0), L);
  const StaticLoops sl{n};
  const mj::MemTag tag_s = scratch_tag();
  const mj::Value n_v = left ? b.ci64(n) : mj::Value{};
  auto elem_idx = [&](mj::Value outer, int inner) -> mj::Value {
    return left ? b.add(outer, b.ci64(inner))
                : b.add(outer, b.mul(b.ci64(inner), k));
  };
  auto accum_outer = [&](mj::Value rhs_buf, const RegVec& rv,
                         const RegVec& cv) {
    for (int c = 0; c < n; ++c)
      for (int r = 0; r < n; ++r) {
        const int p = r + c * n;
        const mj::Value cur = b.load(mj::Type::F64, rhs_buf, p * 8, tag_s);
        b.store(b.add(cur, b.mul(rv.v[r], cv.v[c])), rhs_buf, p * 8, tag_s);
      }
  };
  auto zero_rhs = [&](mj::Value rhs_buf) {
    for (int p = 0; p < n * n; ++p) b.store(b.cf64(0.0), rhs_buf, p * 8, tag_s);
  };

  ir_if_else(
      b, dvd_var,
      [&]() {
        const mj::Value rhs_buf = b.alloca_(static_cast<uint32_t>(n * n * 8));
        zero_rhs(rhs_buf);
        ir_for(b, b.ci64(0), k, [&](mj::Value outer_i) {
          const mj::Value outer = left ? b.mul(outer_i, n_v) : outer_i;
          RegVec yv{};
          for (int i = 0; i < n; ++i)
            yv.v[i] = ir_load_d(b, g_ptr, elem_idx(outer, i));
          emit_tri_sub(b, sl, L, yv, true, false);
          emit_tri_sub(b, sl, L, yv, true, true);
          for (int i = 0; i < n; ++i) {
            const mj::Value idx = elem_idx(outer, i);
            ir_store_d(b, b.add(ir_load_d(b, ab_ptr, idx), yv.v[i]), ab_ptr,
                       idx);
          }
          ir_if(b, div_var, [&]() {
            RegVec xv{};
            for (int c = 0; c < n; ++c)
              xv.v[c] = ir_load_d(b, x_ptr, elem_idx(outer, c));
            accum_outer(rhs_buf, yv, xv);
          });
        });
        ir_if(b, div_var, [&]() {
          for (int p = 0; p < n * n; ++p) {
            const mj::Value acc = b.load(mj::Type::F64, rhs_buf, p * 8, tag_s);
            b.store(b.sub(b.load(mj::Type::F64, aa_ptr, p * 8), acc), aa_ptr,
                    p * 8);
          }
        });
      },
      [&]() {
        ir_if(b, div_var, [&]() {
          const mj::Value rhs_buf = b.alloca_(static_cast<uint32_t>(n * n * 8));
          zero_rhs(rhs_buf);
          ir_for(b, b.ci64(0), k, [&](mj::Value outer_i) {
            const mj::Value outer = left ? b.mul(outer_i, n_v) : outer_i;
            RegVec gv{}, xv{};
            for (int i = 0; i < n; ++i) {
              const mj::Value idx = elem_idx(outer, i);
              gv.v[i] = ir_load_d(b, g_ptr, idx);
              xv.v[i] = ir_load_d(b, x_ptr, idx);
            }
            accum_outer(rhs_buf, gv, xv);
          });
          for (int c = 0; c < n; ++c) {
            RegVec wv{};
            for (int r = 0; r < n; ++r)
              wv.v[r] = b.load(mj::Type::F64, rhs_buf, (r + c * n) * 8, tag_s);
            emit_tri_sub(b, sl, L, wv, true, false);
            emit_tri_sub(b, sl, L, wv, true, true);
            for (int r = 0; r < n; ++r) {
              const int p = r + c * n;
              b.store(b.sub(b.load(mj::Type::F64, aa_ptr, p * 8), wv.v[r]),
                      aa_ptr, p * 8);
            }
          }
        });
      });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_spd_bwd_gen(const mj::Target& target, bool left, mj::Code& code,
                       std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  mj::Builder b(fn, lanes, {mj::Type::I32, {mj::Type::I64}, 0b1});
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

  const mj::MemTag tag_s = scratch_tag();
  const mj::Value l_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value rhs_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value v_buf = b.alloca_(kMaxDim * 8, 16);
  const DynLoops dl{n};
  StackMat A{a_ptr, lda, {}};
  StackMat L{l_buf, n, tag_s};
  StackVec V{v_buf, tag_s};
  emit_potrf(b, dl, A, L, /*check_sym=*/false, b.cf64(0.0));

  ir_if(b, div_var, [&]() {
    ir_for(b, b.ci64(0), b.mul(n, n), [&](mj::Value idx) {
      ir_store_d(b, b.cf64(0.0), rhs_buf, idx, tag_s);
    });
  });

  auto emit_scalar_step = [&](mj::Value k_idx) {
    auto idx2d = [&](mj::Value i, mj::Value ld) {
      return left ? ir_idx2d(b, i, k_idx, ld) : ir_idx2d(b, k_idx, i, ld);
    };
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      V.store(b, i, ir_load_d(b, g_ptr, idx2d(i, ldg)));
    });
    emit_tri_sub(b, dl, L, V, true, false);
    emit_tri_sub(b, dl, L, V, true, true);
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      const mj::Value idx = idx2d(i, ld_ab);
      ir_store_d(b, b.add(ir_load_d(b, ab_ptr, idx), V.load(b, i)), ab_ptr,
                 idx);
    });
    ir_if(b, div_var, [&]() {
      ir_for(b, b.ci64(0), n, [&](mj::Value c) {
        const mj::Value xc = ir_load_d(b, x_ptr, idx2d(c, ldx));
        ir_for(b, b.ci64(0), n, [&](mj::Value r) {
          const mj::Value ridx = ir_idx2d(b, r, c, n);
          ir_store_d(b,
                     b.add(ir_load_d(b, rhs_buf, ridx, tag_s),
                           b.mul(V.load(b, r), xc)),
                     rhs_buf, ridx, tag_s);
        });
      });
    });
  };

  ir_if_else(
      b, dvd_var,
      [&]() {
        if (!left) {
          const mj::Value yv_buf =
              b.alloca_(static_cast<uint32_t>(kMaxDim * lanes * 8), 16);
          const mj::Value xv_buf =
              b.alloca_(static_cast<uint32_t>(kMaxDim * lanes * 8), 16);
          emit_vec_and_tail_loop(
              b, k, lanes,
              [&](mj::Value rv, mj::Value lanes_v) {
                ir_for(b, b.ci64(0), n, [&](mj::Value i) {
                  const mj::Value gv = b.load_idx(mj::Type::F64V, g_ptr,
                                                  ir_idx2d(b, rv, i, ldg), 3);
                  b.store_idx(gv, yv_buf, b.mul(i, lanes_v), 3, tag_s);
                });
                emit_spd_solve_vec_gen(b, n, l_buf, yv_buf, tag_s);
                ir_for(b, b.ci64(0), n, [&](mj::Value i) {
                  const mj::Value yv = b.load_idx(mj::Type::F64V, yv_buf,
                                                  b.mul(i, lanes_v), 3, tag_s);
                  const mj::Value ab_idx = ir_idx2d(b, rv, i, ld_ab);
                  const mj::Value cur =
                      b.load_idx(mj::Type::F64V, ab_ptr, ab_idx, 3);
                  b.store_idx(b.add(cur, yv), ab_ptr, ab_idx, 3);
                });
                ir_if(b, div_var, [&]() {
                  ir_for(b, b.ci64(0), n, [&](mj::Value c) {
                    const mj::Value xv = b.load_idx(mj::Type::F64V, x_ptr,
                                                    ir_idx2d(b, rv, c, ldx), 3);
                    b.store_idx(xv, xv_buf, b.mul(c, lanes_v), 3, tag_s);
                  });
                  ir_for(b, b.ci64(0), n, [&](mj::Value c) {
                    const mj::Value xcv = b.load_idx(
                        mj::Type::F64V, xv_buf, b.mul(c, lanes_v), 3, tag_s);
                    ir_for(b, b.ci64(0), n, [&](mj::Value r) {
                      const mj::Value yrv = b.load_idx(
                          mj::Type::F64V, yv_buf, b.mul(r, lanes_v), 3, tag_s);
                      const mj::Value ridx = ir_idx2d(b, r, c, n);
                      const mj::Value cur = ir_load_d(b, rhs_buf, ridx, tag_s);
                      ir_store_d(b, b.add(cur, b.hadd(b.mul(yrv, xcv))),
                                 rhs_buf, ridx, tag_s);
                    });
                  });
                });
              },
              emit_scalar_step);
        } else {
          ir_for(b, b.ci64(0), k, emit_scalar_step);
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
              V.store(b, r, ir_load_d(b, rhs_buf, ir_idx2d(b, r, c, n), tag_s));
            });
            emit_tri_sub(b, dl, L, V, true, false);
            emit_tri_sub(b, dl, L, V, true, true);
            ir_for(b, b.ci64(0), n, [&](mj::Value r) {
              const mj::Value idx = ir_idx2d(b, r, c, ld_aa);
              ir_store_d(b, b.sub(ir_load_d(b, aa_ptr, idx), V.load(b, r)),
                         aa_ptr, idx);
            });
          });
        });
      });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_qr_solve_bwd_small(const mj::Target& target, int n, mj::Code& code,
                              std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(),
                {mj::Type::I32,
                 {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                  mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                  mj::Type::I32},
                 0b011111110});
  const mj::Value k = b.arg(0), a_ptr = b.arg(1), x_ptr = b.arg(2),
                  g_ptr = b.arg(3), qr_in = b.arg(4), tau_in = b.arg(5),
                  aa_ptr = b.arg(6), ab_ptr = b.arg(7), flags = b.arg(8);
  const mj::Value div_var = b.band(flags, b.ci32(1));
  const mj::Value dvd_var = b.band(flags, b.ci32(2));

  const mj::MemTag tag_s = scratch_tag();
  const mj::Value qr_buf = b.alloca_(static_cast<uint32_t>(n * n * 8));
  const mj::Value tau_buf = b.alloca_(static_cast<uint32_t>(n * 8));

  ir_if_else(
      b,
      b.band(b.cmp(mj::Cond::Ne, qr_in, b.ci64(0)),
             b.cmp(mj::Cond::Ne, tau_in, b.ci64(0))),
      [&]() {
        for (int p = 0; p < n * n; ++p)
          b.store(b.load(mj::Type::F64, qr_in, p * 8), qr_buf, p * 8, tag_s);
        for (int j = 0; j < n; ++j)
          b.store(b.load(mj::Type::F64, tau_in, j * 8), tau_buf, j * 8, tag_s);
      },
      [&]() {
        RegMat A{};
        RegVec tau{};
        for (int c = 0; c < n; ++c)
          for (int r = 0; r < n; ++r)
            A.v[r][c] = b.load(mj::Type::F64, a_ptr, (r + c * n) * 8);
        emit_qr_regs(b, n, A, tau);
        for (int c = 0; c < n; ++c)
          for (int r = 0; r < n; ++r)
            b.store(A.v[r][c], qr_buf, (r + c * n) * 8, tag_s);
        for (int j = 0; j < n; ++j) b.store(tau.v[j], tau_buf, j * 8, tag_s);
      });

  RegMat QR{};
  RegVec tau{};
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < n; ++r)
      QR.v[r][c] = b.load(mj::Type::F64, qr_buf, (r + c * n) * 8, tag_s);
  for (int j = 0; j < n; ++j) {
    tau.v[j] = b.load(mj::Type::F64, tau_buf, j * 8, tag_s);
    b.trap_if(ir_is_not_finite(b, QR.v[j][j]), 1);
    b.trap_if(b.cmp(mj::Cond::Eq, QR.v[j][j], b.cf64(0.0)), 1);
  }

  const StaticLoops sl{n};
  const mj::Value n_v = b.ci64(n);
  ir_for(b, b.ci64(0), k, [&](mj::Value col) {
    const mj::Value off = b.mul(col, n_v);
    RegVec z{};
    for (int i = 0; i < n; ++i)
      z.v[i] = ir_load_d(b, g_ptr, b.add(off, b.ci64(i)));
    emit_tri_sub(b, sl, QR, z, /*lower=*/false, /*trans=*/true);
    for (int j = n - 2; j >= 0; --j)
      emit_apply_reflector_regs(b, n, j, QR, tau.v[j], z);
    ir_if(b, dvd_var, [&]() {
      for (int r = 0; r < n; ++r) {
        const mj::Value idx = b.add(off, b.ci64(r));
        ir_store_d(b, b.add(ir_load_d(b, ab_ptr, idx), z.v[r]), ab_ptr, idx);
      }
    });
    ir_if(b, div_var, [&]() {
      RegVec xv{};
      for (int c = 0; c < n; ++c)
        xv.v[c] = ir_load_d(b, x_ptr, b.add(off, b.ci64(c)));
      for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r) {
          const int p = (r + c * n) * 8;
          b.store(
              b.sub(b.load(mj::Type::F64, aa_ptr, p), b.mul(z.v[r], xv.v[c])),
              aa_ptr, p);
        }
    });
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_qr_bwd_gen(const mj::Target& target, mj::Code& code,
                      std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(), {mj::Type::I32, {mj::Type::I64}, 0b1});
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

  const mj::MemTag tag_s = scratch_tag();
  const mj::Value qr_buf = b.alloca_(kMaxDim * kMaxDim * 8, 16);
  const mj::Value tau_buf = b.alloca_(kMaxDim * 8, 16);
  const mj::Value z_buf = b.alloca_(kMaxDim * 8, 16);
  const DynLoops dl{n};
  StackMat QR{qr_buf, n, tag_s};
  StackVec Z{z_buf, tag_s};

  ir_if_else(
      b,
      b.band(b.cmp(mj::Cond::Ne, qr_in, b.ci64(0)),
             b.cmp(mj::Cond::Ne, tau_in, b.ci64(0))),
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
            QR.store(b, r, c, ir_load_d(b, a_ptr, ir_idx2d(b, r, c, lda)));
          });
        });
        emit_geqrf_inplace(b, n, n, qr_buf, n, tau_buf);
      });

  ir_for(b, b.ci64(0), n, [&](mj::Value i) {
    const mj::Value rii = QR.load(b, i, i);
    b.trap_if(ir_is_not_finite(b, rii), 1);
    b.trap_if(b.cmp(mj::Cond::Eq, rii, b.cf64(0.0)), 1);
  });

  ir_for(b, b.ci64(0), k, [&](mj::Value col) {
    ir_for(b, b.ci64(0), n, [&](mj::Value i) {
      Z.store(b, i, ir_load_d(b, g_ptr, ir_idx2d(b, i, col, ldg)));
    });
    emit_tri_sub(b, dl, QR, Z, /*lower=*/false, /*trans=*/true);
    ir_for_rev(b, b.ci64(0), n, [&](mj::Value j) {
      emit_apply_reflector_gen(b, n, j, qr_buf, tau_buf, z_buf, tag_s);
    });
    ir_if(b, dvd_var, [&]() {
      ir_for(b, b.ci64(0), n, [&](mj::Value r) {
        const mj::Value idx = ir_idx2d(b, r, col, ld_ab);
        ir_store_d(b, b.add(ir_load_d(b, ab_ptr, idx), Z.load(b, r)), ab_ptr,
                   idx);
      });
    });
    ir_if(b, div_var, [&]() {
      ir_for(b, b.ci64(0), n, [&](mj::Value c) {
        const mj::Value xc = ir_load_d(b, x_ptr, ir_idx2d(b, c, col, ldx));
        ir_for(b, b.ci64(0), n, [&](mj::Value r) {
          const mj::Value idx = ir_idx2d(b, r, c, ld_aa);
          ir_store_d(b,
                     b.sub(ir_load_d(b, aa_ptr, idx), b.mul(Z.load(b, r), xc)),
                     aa_ptr, idx);
        });
      });
    });
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

bool build_mnc_fwd_small(const mj::Target& target, int n, mj::Code& code,
                         std::string* err) {
  mj::Function fn;
  mj::Builder b(fn, target.f64_lanes(),
                {mj::Type::I32,
                 {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                  mj::Type::I64, mj::Type::I32},
                 0b011111});
  const mj::Value y_ptr = b.arg(0), mu_ptr = b.arg(1), l_ptr = b.arg(2),
                  scratch = b.arg(3), out_quad = b.arg(4), flags = b.arg(5);

  RegMat L{};
  RegVec h{};
  for (int c = 0; c < n; ++c)
    for (int r = c; r < n; ++r)
      L.v[r][c] = b.load(mj::Type::F64, l_ptr, (r + c * n) * 8);
  for (int i = 0; i < n; ++i) {
    // Subnormal or non-finite L diagonals diverge between division and
    // LAPACK reciprocal-first solve (e.g. 0 * (1 / 1e-310) = NaN).
    b.trap_if(b.bor(ir_is_not_finite(b, L.v[i][i]),
                    b.cmp(mj::Cond::Lt, L.v[i][i], b.cf64(1e-300))),
              1);
    h.v[i] = b.sub(b.load(mj::Type::F64, y_ptr, i * 8),
                   b.load(mj::Type::F64, mu_ptr, i * 8));
  }
  const StaticLoops sl{n};
  emit_tri_sub(b, sl, L, h, /*lower=*/true, /*trans=*/false);

  mj::Value quad = b.cf64(0.0);
  for (int i = 0; i < n; ++i) quad = b.add(quad, b.mul(h.v[i], h.v[i]));
  b.store(b.mul(b.cf64(-0.5), quad), out_quad, 0);

  ir_if(b, b.band(flags, b.ci32(8)), [&]() {
    RegVec s = h;
    emit_tri_sub(b, sl, L, s, /*lower=*/true, /*trans=*/true);
    const mj::Value m0 = b.band(flags, b.ci32(1));
    const mj::Value m1 = b.band(flags, b.ci32(2));
    const mj::Value m2 = b.band(flags, b.ci32(4));
    const mj::Value zero = b.cf64(0.0);
    for (int i = 0; i < n; ++i) {
      b.store(b.select(m0, b.neg(s.v[i]), zero), scratch, i * 8);
      b.store(b.select(m1, s.v[i], zero), scratch, (n + i) * 8);
    }
    ir_if_else(
        b, m2,
        [&]() {
          // inv_L = L^{-1} (lower triangular), partial_L = s * h^T - inv_L^T.
          mj::Value invL[4][4];
          for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) {
              if (r < c) {
                invL[r][c] = zero;
              } else if (r == c) {
                invL[r][c] = b.div(b.cf64(1.0), L.v[r][r]);
              } else {
                mj::Value sum = zero;
                for (int p = c; p < r; ++p)
                  sum = b.add(sum, b.mul(L.v[r][p], invL[p][c]));
                invL[r][c] = b.div(b.neg(sum), L.v[r][r]);
              }
            }
          }
          for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) {
              const mj::Value pv = b.sub(b.mul(s.v[r], h.v[c]), invL[c][r]);
              b.trap_if(ir_is_not_finite(b, pv), 1);
              b.store(pv, scratch, (2 * n + r + c * n) * 8);
            }
          }
          for (int i = 0; i < n; ++i) b.trap_if(ir_is_not_finite(b, s.v[i]), 1);
        },
        [&]() {
          for (int p = 0; p < n * n; ++p)
            b.store(zero, scratch, (2 * n + p) * 8);
        });
  });
  b.ret(b.ci32(0));
  return compile_fn(fn, target, code, err);
}

inline const StanSmallKernels* get_stan_kernels() noexcept {
  return g_stan_cache.get_or_init([](uint64_t, StanSmallKernels& sk) -> bool {
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;

    sk.info.available = true;
    sk.info.lanes = target.f64_lanes();
    sk.info.has_fma = target.has_fma;
    sk.info.max_spills = 0;
    sk.info.target_name = target.name();

    SmallKernelBatch<StanSmallKernels> batch;
    batch.codes.reserve(19);
    batch.bindings.reserve(19);
    mj::Code c;
    std::string err;
    for (int n = 1; n <= 4; ++n) {
      if (!build_spd_solve_bwd_small(target, n, true, c, &err) ||
          !batch.add(std::move(c), &sk, sk.spd_l_bwd[n]) ||
          !build_spd_solve_bwd_small(target, n, false, c, &err) ||
          !batch.add(std::move(c), &sk, sk.spd_r_bwd[n]) ||
          !build_qr_solve_bwd_small(target, n, c, &err) ||
          !batch.add(std::move(c), &sk, sk.qr_bwd[n]) ||
          !build_mnc_fwd_small(target, n, c, &err) ||
          !batch.add(std::move(c), &sk, sk.mnc_fwd[n])) {
        return false;
      }
    }
    if (!build_spd_bwd_gen(target, true, c, &err) ||
        !batch.add(std::move(c), &sk, sk.spd_l_bwd_gen) ||
        !build_spd_bwd_gen(target, false, c, &err) ||
        !batch.add(std::move(c), &sk, sk.spd_r_bwd_gen) ||
        !build_qr_bwd_gen(target, c, &err) ||
        !batch.add(std::move(c), &sk, sk.qr_bwd_gen)) {
      return false;
    }
    return batch.install(sk, &err);
  });
}

#endif  // STANLI_JIT_SMALL_AD_BACKEND

}  // namespace

bool active() noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::small::active();
#else
  return false;
#endif
}

Info info() noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return Info{};
  const auto src = veclift::blas::small::info();
  Info out{};
  out.available = src.available;
  out.lanes = src.lanes;
  out.has_fma = src.has_fma;
  out.max_spills = src.max_spills;
  out.total_code_bytes = src.total_code_bytes;
  out.num_kernels = src.num_kernels;
  out.target_name = src.target_name;
#ifdef STANLI_JIT_SMALL_AD_BACKEND
  const StanSmallKernels* sk = get_stan_kernels();
  if (sk) {
    out.max_spills = std::max(out.max_spills, sk->info.max_spills);
    out.total_code_bytes += sk->info.total_code_bytes;
    out.num_kernels += sk->info.num_kernels;
  } else {
    out.available = false;
  }
#endif
  return out;
#else
  return Info{};
#endif
}

bool can_handle(int64_t n) noexcept {
  return n >= 1 && n <= kMaxDim && active();
}

int potrf_lower(int64_t n, const double* a, int64_t lda, double* l, int64_t ldl,
                double sym_tol) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::potrf_lower(n, a, lda, l, ldl, sym_tol);
#else
  (void)n, (void)a, (void)lda, (void)l, (void)ldl, (void)sym_tol;
  return -1;
#endif
}

int spd_solve_left_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* b, int64_t ldb, double* x, int64_t ldx,
                       double sym_tol) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::spd_solve_left_fwd(n, k, a, lda, b, ldb, x, ldx,
                                                  sym_tol);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
  (void)sym_tol;
  return -1;
#endif
}

int spd_solve_right_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* b, int64_t ldb, double* x, int64_t ldx,
                        double sym_tol) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::spd_solve_right_fwd(n, k, a, lda, b, ldb, x, ldx,
                                                   sym_tol);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
  (void)sym_tol;
  return -1;
#endif
}

int spd_solve_left_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* x, int64_t ldx, const double* g,
                       int64_t ldg, bool divisor_var, bool dividend_var,
                       double* adj_a, int64_t ld_aa, double* adj_b,
                       int64_t ld_ab) noexcept {
#ifdef STANLI_JIT_SMALL_AD_BACKEND
  if (jit_disabled_by_env()) return -1;
  if (!divisor_var && !dividend_var) return 0;
  if (n < 1 || n > kMaxDim || k < 0 || !a || !g || lda < n || ldg < n)
    return -1;
  if (divisor_var && (!adj_a || !x || ld_aa < n || ldx < n)) return -1;
  if (dividend_var && (!adj_b || ld_ab < n)) return -1;
  const StanSmallKernels* sk = get_stan_kernels();
  if (!sk) return -1;
  const int32_t flags = (divisor_var ? 1 : 0) | (dividend_var ? 2 : 0);
  if (n <= 4 && lda == n && (!divisor_var || (ldx == n && ld_aa == n)) &&
      ldg == n && (!dividend_var || ld_ab == n)) {
    return mj::call_entry(sk->spd_l_bwd[n], k, a, x, g, adj_a, adj_b, flags);
  }
  const GenSpdBwdArgs args{n,   k,     a,     lda,   x,     ldx,  g,
                           ldg, adj_a, ld_aa, adj_b, ld_ab, flags};
  return mj::call_entry(sk->spd_l_bwd_gen, &args);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)x, (void)ldx, (void)g, (void)ldg;
  (void)divisor_var, (void)dividend_var, (void)adj_a, (void)ld_aa, (void)adj_b;
  (void)ld_ab;
  return -1;
#endif
}

int spd_solve_right_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* x, int64_t ldx, const double* g,
                        int64_t ldg, bool divisor_var, bool dividend_var,
                        double* adj_a, int64_t ld_aa, double* adj_b,
                        int64_t ld_ab) noexcept {
#ifdef STANLI_JIT_SMALL_AD_BACKEND
  if (jit_disabled_by_env()) return -1;
  if (!divisor_var && !dividend_var) return 0;
  if (n < 1 || n > kMaxDim || k < 0 || !a || !g || lda < n || ldg < k)
    return -1;
  if (divisor_var && (!adj_a || !x || ld_aa < n || ldx < k)) return -1;
  if (dividend_var && (!adj_b || ld_ab < k)) return -1;
  const StanSmallKernels* sk = get_stan_kernels();
  if (!sk) return -1;
  const int32_t flags = (divisor_var ? 1 : 0) | (dividend_var ? 2 : 0);
  if (n <= 4 && lda == n && (!divisor_var || (ldx == k && ld_aa == n)) &&
      ldg == k && (!dividend_var || ld_ab == k)) {
    return mj::call_entry(sk->spd_r_bwd[n], k, a, x, g, adj_a, adj_b, flags);
  }
  const GenSpdBwdArgs args{n,   k,     a,     lda,   x,     ldx,  g,
                           ldg, adj_a, ld_aa, adj_b, ld_ab, flags};
  return mj::call_entry(sk->spd_r_bwd_gen, &args);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)x, (void)ldx, (void)g, (void)ldg;
  (void)divisor_var, (void)dividend_var, (void)adj_a, (void)ld_aa, (void)adj_b;
  (void)ld_ab;
  return -1;
#endif
}

int trsm(bool left, bool lower, bool trans, bool unit, int64_t n, int64_t k,
         const double* a, int64_t lda, double* b, int64_t ldb) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::trsm(left, lower, trans, unit, n, k, a, lda, b,
                                    ldb);
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)n, (void)k;
  (void)a, (void)lda, (void)b, (void)ldb;
  return -1;
#endif
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::geqrf(m, n, a, lda, tau);
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int orgqr(int64_t m, int64_t n, double* a, int64_t lda,
          const double* tau) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::orgqr(m, n, a, lda, tau);
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int qr_solve_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* b, int64_t ldb, double* x, int64_t ldx,
                 double* qr_out, double* tau_out) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::qr_solve_fwd(n, k, a, lda, b, ldb, x, ldx,
                                            qr_out, tau_out);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
  (void)qr_out, (void)tau_out;
  return -1;
#endif
}

int qr_solve_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* x, int64_t ldx, const double* g, int64_t ldg,
                 const double* qr_in, const double* tau_in, bool divisor_var,
                 bool dividend_var, double* adj_a, int64_t ld_aa, double* adj_b,
                 int64_t ld_ab) noexcept {
#ifdef STANLI_JIT_SMALL_AD_BACKEND
  if (jit_disabled_by_env()) return -1;
  if (!divisor_var && !dividend_var) return 0;
  if (n < 1 || n > kMaxDim || k < 0 || !a || !g || lda < n || ldg < n)
    return -1;
  if (divisor_var && (!adj_a || !x || ld_aa < n || ldx < n)) return -1;
  if (dividend_var && (!adj_b || ld_ab < n)) return -1;
  const StanSmallKernels* sk = get_stan_kernels();
  if (!sk) return -1;
  const double* q_src = (qr_in && tau_in) ? qr_in : nullptr;
  const double* t_src = (qr_in && tau_in) ? tau_in : nullptr;
  const int32_t flags = (divisor_var ? 1 : 0) | (dividend_var ? 2 : 0);
  if (n <= 4 && lda == n && (!divisor_var || (ldx == n && ld_aa == n)) &&
      ldg == n && (!dividend_var || ld_ab == n)) {
    return mj::call_entry(sk->qr_bwd[n], k, a, x, g, q_src, t_src, adj_a, adj_b,
                          flags);
  }
  const GenQrBwdArgs args{n,     k,     a,     lda,   x,     ldx,   g,    ldg,
                          q_src, t_src, adj_a, ld_aa, adj_b, ld_ab, flags};
  return mj::call_entry(sk->qr_bwd_gen, &args);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)x, (void)ldx, (void)g, (void)ldg;
  (void)qr_in, (void)tau_in, (void)divisor_var, (void)dividend_var;
  (void)adj_a, (void)ld_aa, (void)adj_b, (void)ld_ab;
  return -1;
#endif
}

int mnc_fwd(int64_t n, const double* y, const double* mu, const double* l,
            unsigned mask, bool propto, bool record, double* scratch,
            double* out_logp) noexcept {
#ifdef STANLI_JIT_SMALL_AD_BACKEND
  if (jit_disabled_by_env()) return -1;
  if (n < 1 || n > 4 || !y || !mu || !l || !out_logp) return -1;
  if (record && !scratch) return -1;
  const StanSmallKernels* sk = get_stan_kernels();
  if (!sk) return -1;
  double logp = propto ? 0.0 : kNegLogSqrtTwoPi * static_cast<double>(n);
  if (propto && mask == 0) {
    *out_logp = logp;
    return 0;
  }
  double quad = 0.0;
  const int32_t flags = static_cast<int32_t>((mask & 7u) | (record ? 8u : 0u));
  const int rc =
      mj::call_entry(sk->mnc_fwd[n], y, mu, l, scratch, &quad, flags);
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
  (void)n, (void)y, (void)mu, (void)l, (void)mask, (void)propto, (void)record;
  (void)scratch, (void)out_logp;
  return -1;
#endif
}

}  // namespace jit_small_linalg
}  // namespace stanli
