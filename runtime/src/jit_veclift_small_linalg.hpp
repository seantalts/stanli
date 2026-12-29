#ifndef STANLI_JIT_VECLIFT_SMALL_LINALG_HPP
#define STANLI_JIT_VECLIFT_SMALL_LINALG_HPP

// Inline veclift::blas::small_ir lowerings for small dense linear algebra
// (OP_CHOLESKY, OP_MDIVIDE_{LEFT,RIGHT}_{TRI_LOW,SPD}, single-vector
// OP_MULTI_NORMAL_CHOL_LPDF, and OP_BOUNDED_{CHOLESKY,MDIVIDE_LEFT_*}),
// included inside stanli::ir::cppjit::Emit in jit_veclift_ops.cpp.
//
// Every non-trivial validation/cancellation/non-finite check branches once to
// the exact C++ kernel fallback (emit_site_call), keeping error messages,
// Eigen fallbacks, and bitwise interpreter parity intact.

#include <stanli/block_math_prim.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/jit_small_linalg.hpp>
#include <stanli/kernel_call.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_semantics.hpp>
#include <veclift/small_linalg_ir.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {
namespace cppjit {
namespace small_linalg_emit {

using namespace veclift::blas::small_ir;
using mj::Cond;
using mj::Type;
using mj::Value;

inline double cold_log_scalar(double x) noexcept {
  return block_math::log_scalar(x);
}

inline bool spans_overlap(int64_t a, int64_t na, int64_t c, int64_t nc) {
  return a < c + nc && c < a + na;
}

inline Value is_nan(mj::Builder& b, Value x) { return b.cmp(Cond::Ne, x, x); }

inline Value is_bad_bounded_dim(mj::Builder& b, Value raw, int64_t max_dim,
                                Value& safe_i) {
  Value bad = ir_is_not_finite(b, raw);
  bad = b.bor(bad, b.cmp(Cond::Lt, raw, b.cf64(0.0)));
  bad = b.bor(bad, b.cmp(Cond::Gt, raw, b.cf64(static_cast<double>(max_dim))));
  // Clamp before f64_to_i64 so NaN/Inf/out-of-range inputs never trigger UB.
  safe_i = b.f64_to_i64(b.select(bad, b.cf64(0.0), raw));
  bad = b.bor(bad, b.cmp(Cond::Ne, b.i64_to_f64(safe_i), raw));
  return bad;
}

inline void load_reg_mat(mj::Builder& b, int n, Value ptr, mj::MemTag tag,
                         bool sym_upper, RegMat& M) {
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < n; ++r)
      if (r >= c || sym_upper)
        M.v[r][c] = b.load(Type::F64, ptr, (r + c * n) * 8, tag);
}

inline void store_reg_mat_lower_zero_upper(mj::Builder& b, int n, Value ptr,
                                           mj::MemTag tag, const RegMat& L) {
  for (int c = 0; c < n; ++c) {
    for (int r = 0; r < c; ++r) b.store(b.cf64(0.0), ptr, (r + c * n) * 8, tag);
    for (int r = c; r < n; ++r) b.store(L.v[r][c], ptr, (r + c * n) * 8, tag);
  }
}

// Inline OP_CHOLESKY fwd (n = 1..4) and bwd (n = 1..2).
template <typename VrunFn, typename ArunFn, typename InArrFn, typename AdjArrFn,
          typename FallbackFn>
bool emit_cholesky(mj::Builder& b, const KernelSite& site, const KernelSlot& k,
                   bool backward, Value V_, Value A_, VrunFn&& vrun,
                   ArunFn&& arun, InArrFn&& in_arr, AdjArrFn&& adj_arr,
                   FallbackFn&& with_fallback) {
  if (site.udata || site.scratch_len != 0 || site.idata.size() != 1)
    return false;
  const int64_t n64 = site.idata[0];
  if (k.n != 1 || k.in_len[0] != n64 * n64 || k.out_len != n64 * n64)
    return false;
  if (!backward) {
    if (n64 < 1 || n64 > 4) return false;
    if (!k.in_src[0] &&
        spans_overlap(k.out_off, n64 * n64, k.in_off[0], n64 * n64))
      return false;
    const int n = static_cast<int>(n64);
    const auto [a_ptr, a_tag] = in_arr(0);
    const Value out_ptr = b.add(V_, b.ci64(k.out_off * 8));
    const mj::MemTag out_tag = vrun(k.out_off, n64 * n64);
    const bool check_sym = (site.variant & kCholKnownSymmetric) == 0u;
    RegMat A{}, L{};
    load_reg_mat(b, n, a_ptr, a_tag, check_sym, A);
    const Value bad = emit_potrf_regs_checked(
        b, n, A, check_sym, b.cf64(stanli::checks::kConstraintTolerance), L);
    with_fallback(bad, [&]() {
      store_reg_mat_lower_zero_upper(b, n, out_ptr, out_tag, L);
    });
    return true;
  }
  if (n64 < 1 || n64 > 2 || k.out_adj < 0 || k.in_adj[0] < 0 ||
      k.out_adj_len != n64 * n64)
    return false;
  (void)A_;
  (void)arun;
  if (spans_overlap(k.in_adj[0], n64 * n64, k.out_adj, n64 * n64)) return false;
  const Value l_ptr = b.add(V_, b.ci64(k.out_off * 8));
  const mj::MemTag l_tag = vrun(k.out_off, n64 * n64);
  const auto [g_ptr, g_tag] = adj_arr(k.out_adj, n64 * n64);
  const auto [da_ptr, da_tag] = adj_arr(k.in_adj[0], n64 * n64);
  if (n64 == 1) {
    const Value l00 = b.load(Type::F64, l_ptr, 0, l_tag);
    const Value g00 = b.load(Type::F64, g_ptr, 0, g_tag);
    const Value a00 = b.div(b.mul(b.cf64(0.5), g00), l00);
    b.store(b.add(b.load(Type::F64, da_ptr, 0, da_tag), a00), da_ptr, 0,
            da_tag);
    return true;
  }
  // Exact match to chol_bwd_small for n == 2.
  const Value l00 = b.load(Type::F64, l_ptr, 0, l_tag);
  const Value l10 = b.load(Type::F64, l_ptr, 8, l_tag);
  const Value l11 = b.load(Type::F64, l_ptr, 24, l_tag);
  Value g00 = b.load(Type::F64, g_ptr, 0, g_tag);
  Value g10 = b.load(Type::F64, g_ptr, 8, g_tag);
  const Value g11 = b.load(Type::F64, g_ptr, 24, g_tag);
  const Value a11 = b.div(b.mul(b.cf64(0.5), g11), l11);
  g10 = b.sub(g10, b.mul(a11, l10));
  g10 = b.sub(g10, b.mul(a11, l10));
  const Value a10 = b.div(g10, l00);
  g00 = b.sub(g00, b.div(b.mul(g10, l10), l00));
  const Value a00 = b.div(b.mul(b.cf64(0.5), g00), l00);
  b.store(b.add(b.load(Type::F64, da_ptr, 0, da_tag), a00), da_ptr, 0, da_tag);
  b.store(b.add(b.load(Type::F64, da_ptr, 8, da_tag), a10), da_ptr, 8, da_tag);
  b.store(b.add(b.load(Type::F64, da_ptr, 24, da_tag), a11), da_ptr, 24,
          da_tag);
  return true;
}

// Inline OP_MDIVIDE_{LEFT,RIGHT}_{TRI_LOW,SPD} for 1 <= n, k <= 4.
template <typename VrunFn, typename InArrFn, typename AdjArrFn,
          typename FallbackFn>
bool emit_small_solve(mj::Builder& b, const KernelSite& site,
                      const KernelSlot& k, bool backward, Value V_,
                      VrunFn&& vrun, InArrFn&& in_arr, AdjArrFn&& adj_arr,
                      FallbackFn&& with_fallback) {
  if (site.udata || site.scratch_len != 0 || site.idata.size() != 2 || k.n != 2)
    return false;
  const bool left = (site.opcode == OP_MDIVIDE_LEFT_TRI_LOW ||
                     site.opcode == OP_MDIVIDE_LEFT_SPD);
  const bool spd = (site.opcode == OP_MDIVIDE_LEFT_SPD ||
                    site.opcode == OP_MDIVIDE_RIGHT_SPD);
  const int64_t n64 = site.idata[0], rhs64 = site.idata[1];
  if (n64 < 1 || n64 > 4 || rhs64 < 1 || rhs64 > 4) return false;
  const int ai = left ? 0 : 1, bi = left ? 1 : 0;
  const int64_t nk = n64 * rhs64, nn = n64 * n64;
  if (k.in_len[ai] != nn || k.in_len[bi] != nk || k.out_len != nk) return false;
  const int n = static_cast<int>(n64), rhs = static_cast<int>(rhs64);
  const StaticLoops sl{n};
  const auto [a_ptr, a_tag] = in_arr(ai);
  const auto elem_off = [&](int r, int c) {
    return (left ? (r + c * n) : (c + r * rhs)) * 8;
  };
  if (!backward) {
    if ((!k.in_src[ai] && spans_overlap(k.out_off, nk, k.in_off[ai], nn)) ||
        (!k.in_src[bi] && spans_overlap(k.out_off, nk, k.in_off[bi], nk)))
      return false;
    const auto b_in = in_arr(bi);
    const Value b_ptr = b_in.first;
    const mj::MemTag b_tag = b_in.second;
    const Value out_ptr = b.add(V_, b.ci64(k.out_off * 8));
    const mj::MemTag out_tag = vrun(k.out_off, nk);
    RegMat A{}, L{};
    load_reg_mat(b, n, a_ptr, a_tag, spd, A);
    Value bad = b.ci32(0);
    if (spd)
      bad = emit_potrf_regs_checked(
          b, n, A, true, b.cf64(stanli::checks::kConstraintTolerance), L);
    else
      L = A;
    auto body = [&]() {
      for (int c = 0; c < rhs; ++c) {
        RegVec x{};
        for (int r = 0; r < n; ++r)
          x.v[r] = b.load(Type::F64, b_ptr, elem_off(r, c), b_tag);
        if (spd) {
          emit_tri_sub(b, sl, L, x, true, false);
          emit_tri_sub(b, sl, L, x, true, true);
        } else {
          emit_tri_sub(b, sl, L, x, true, !left);
        }
        for (int r = 0; r < n; ++r)
          b.store(x.v[r], out_ptr, elem_off(r, c), out_tag);
      }
    };
    if (spd)
      with_fallback(bad, body);
    else
      body();
    return true;
  }
  bool div_var = true, dvd_var = true;
  switch ((site.variant >> 2u) & 3u) {
    case 1u:
      dvd_var = false;
      break;
    case 2u:
      div_var = false;
      break;
    default:
      break;
  }
  div_var = div_var && k.in_adj[ai] >= 0;
  dvd_var = dvd_var && k.in_adj[bi] >= 0;
  if (!div_var && !dvd_var) return false;
  if (k.out_adj < 0 || k.out_adj_len != nk) return false;
  if ((div_var && spans_overlap(k.in_adj[ai], nn, k.out_adj, nk)) ||
      (dvd_var && spans_overlap(k.in_adj[bi], nk, k.out_adj, nk)) ||
      (div_var && dvd_var && spans_overlap(k.in_adj[ai], nn, k.in_adj[bi], nk)))
    return false;
  const Value x_ptr = b.add(V_, b.ci64(k.out_off * 8));
  const mj::MemTag x_tag = vrun(k.out_off, nk);
  const auto g_in = adj_arr(k.out_adj, nk);
  const Value g_ptr = g_in.first;
  const mj::MemTag g_tag = g_in.second;
  RegMat A{}, L{};
  load_reg_mat(b, n, a_ptr, a_tag, false, A);
  Value bad = b.ci32(0);
  if (spd)
    bad = emit_potrf_regs_checked(b, n, A, false, b.cf64(0.0), L);
  else
    L = A;
  auto body = [&]() {
    RegMat dA{};
    if (div_var)
      for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r) dA.v[r][c] = b.cf64(0.0);
    if (dvd_var) {
      const auto [ab_ptr, ab_tag] = adj_arr(k.in_adj[bi], nk);
      for (int c = 0; c < rhs; ++c) {
        RegVec y{}, xv{};
        for (int r = 0; r < n; ++r)
          y.v[r] = b.load(Type::F64, g_ptr, elem_off(r, c), g_tag);
        if (spd) {
          emit_tri_sub(b, sl, L, y, true, false);
          emit_tri_sub(b, sl, L, y, true, true);
        } else {
          emit_tri_sub(b, sl, L, y, true, left);
        }
        for (int r = 0; r < n; ++r) {
          const int off = elem_off(r, c);
          b.store(b.add(b.load(Type::F64, ab_ptr, off, ab_tag), y.v[r]), ab_ptr,
                  off, ab_tag);
        }
        if (div_var) {
          for (int r = 0; r < n; ++r)
            xv.v[r] = b.load(Type::F64, x_ptr, elem_off(r, c), x_tag);
          const bool tx = (!spd && !left);
          for (int cc = 0; cc < n; ++cc)
            for (int rr = 0; rr < n; ++rr)
              dA.v[rr][cc] = b.add(
                  dA.v[rr][cc],
                  b.mul(tx ? xv.v[rr] : y.v[rr], tx ? y.v[cc] : xv.v[cc]));
        }
      }
    } else if (div_var) {
      for (int c = 0; c < rhs; ++c) {
        RegVec gv{}, xv{};
        for (int r = 0; r < n; ++r) {
          const int off = elem_off(r, c);
          gv.v[r] = b.load(Type::F64, g_ptr, off, g_tag);
          xv.v[r] = b.load(Type::F64, x_ptr, off, x_tag);
        }
        for (int cc = 0; cc < n; ++cc)
          for (int rr = 0; rr < n; ++rr)
            dA.v[rr][cc] = b.add(dA.v[rr][cc], b.mul(gv.v[rr], xv.v[cc]));
      }
      for (int cc = 0; cc < n; ++cc) {
        RegVec w{};
        for (int rr = 0; rr < n; ++rr) w.v[rr] = dA.v[rr][cc];
        if (spd) {
          emit_tri_sub(b, sl, L, w, true, false);
          emit_tri_sub(b, sl, L, w, true, true);
        } else {
          emit_tri_sub(b, sl, L, w, true, left);
        }
        for (int rr = 0; rr < n; ++rr) dA.v[rr][cc] = w.v[rr];
      }
    }
    if (div_var) {
      const auto [aa_ptr, aa_tag] = adj_arr(k.in_adj[ai], nn);
      for (int cc = 0; cc < n; ++cc) {
        const int r0 = spd ? 0 : cc;
        for (int rr = r0; rr < n; ++rr) {
          const int off = (rr + cc * n) * 8;
          const Value v =
              (!spd && !dvd_var && !left) ? dA.v[cc][rr] : dA.v[rr][cc];
          b.store(b.sub(b.load(Type::F64, aa_ptr, off, aa_tag), v), aa_ptr, off,
                  aa_tag);
        }
      }
    }
  };
  if (spd)
    with_fallback(bad, body);
  else
    body();
  return true;
}

// Inline single-vector OP_MULTI_NORMAL_CHOL_LPDF forward (1 <= n <= 4),
// matching jit_small_linalg::detail::mnc_fwd_small_n exactly.
template <typename VrunFn, typename InArrFn, typename FallbackFn>
bool emit_mnc_fwd(mj::Builder& b, const KernelSite& site, const KernelSlot& k,
                  Value V_, VrunFn&& vrun, Value scratch_ptr, mj::MemTag s_tag,
                  bool record, InArrFn&& in_arr, FallbackFn&& with_fallback) {
  if (site.udata || k.n != 3 || k.out_len != 1) return false;
  const VectorizedLayout layout =
      vectorized_layout(site.idata.data(), (int64_t)site.idata.size(), 2);
  if (layout.is_array(0) || layout.is_array(1)) return false;
  const int64_t n64 = layout.width;
  if (n64 < 1 || n64 > 4 || k.in_len[0] != n64 || k.in_len[1] != n64 ||
      k.in_len[2] != n64 * n64)
    return false;
  if (record && k.scratch_len != 2 * n64 + n64 * n64) return false;
  const int n = static_cast<int>(n64);
  const DensityMode mode = DensityMode::of(site.variant);
  const unsigned mask = mode.active & 7u;
  // Recording L partials (invL + pbuf + s + h + L) exceeds 16 XMM registers
  // at n >= 3 on x86-64; keep n <= 2 register-resident inline and delegate
  // larger active-L calls to the C++ mnc_fwd_small kernel.
  if (record && (mask & 4u) && n > 2) return false;
  const bool propto = mode.propto;
  const Value out_ptr = b.add(V_, b.ci64(k.out_off * 8));
  const mj::MemTag out_tag = vrun(k.out_off, 1);
  const auto [y_ptr, y_tag] = in_arr(0);
  const auto [mu_ptr, mu_tag] = in_arr(1);
  if (propto && mask == 0u) {
    Value bad_ym = b.ci32(0);
    for (int i = 0; i < n; ++i) {
      bad_ym = b.bor(bad_ym, is_nan(b, b.load(Type::F64, y_ptr, i * 8, y_tag)));
      bad_ym = b.bor(bad_ym, ir_is_not_finite(
                                 b, b.load(Type::F64, mu_ptr, i * 8, mu_tag)));
    }
    with_fallback(bad_ym, [&]() { b.store(b.cf64(0.0), out_ptr, 0, out_tag); });
    return true;
  }
  const auto [l_ptr, l_tag] = in_arr(2);
  const StaticLoops sl{n};
  RegMat L{};
  load_reg_mat(b, n, l_ptr, l_tag, false, L);
  Value bad = b.ci32(0);
  RegVec h{};
  for (int i = 0; i < n; ++i) {
    const Value yi = b.load(Type::F64, y_ptr, i * 8, y_tag);
    const Value mi = b.load(Type::F64, mu_ptr, i * 8, mu_tag);
    bad = b.bor(bad, is_nan(b, yi));
    bad = b.bor(bad, ir_is_not_finite(b, mi));
    bad = b.bor(bad, ir_is_not_finite(b, L.v[i][i]));
    bad = b.bor(bad, b.cmp(Cond::Lt, L.v[i][i], b.cf64(1e-300)));
    h.v[i] = b.sub(yi, mi);
  }
  with_fallback(bad, [&]() {
    emit_tri_sub(b, sl, L, h, true, false);
    Value quad = b.cf64(0.0);
    for (int i = 0; i < n; ++i) quad = b.add(quad, b.mul(h.v[i], h.v[i]));
    Value logp = propto
                     ? b.cf64(0.0)
                     : b.cf64(jit_small_linalg::detail::kNegLogSqrtTwoPi * n);
    if (!propto || (mask & 4u)) {
      const mj::Sig log_sig{Type::F64, {Type::F64}};
      Value log_det = b.cf64(0.0);
      for (int i = 0; i < n; ++i)
        log_det = b.add(log_det, b.call((const void*)&cold_log_scalar, log_sig,
                                        {L.v[i][i]}));
      logp = b.sub(logp, log_det);
    }
    logp = b.add(logp, b.mul(b.cf64(-0.5), quad));
    Value bad2 = (mask & 4u) ? ir_is_not_finite(b, logp) : b.ci32(0);
    RegVec s = h;
    RegMat pbuf{};
    if (record) {
      emit_tri_sub(b, sl, L, s, true, true);
      if (mask & 4u) {
        RegMat invL{};
        for (int c = 0; c < n; ++c) {
          invL.v[c][c] = b.div(b.cf64(1.0), L.v[c][c]);
          for (int r = c + 1; r < n; ++r) {
            Value acc = b.cf64(0.0);
            for (int p = c; p < r; ++p)
              acc = b.add(acc, b.mul(L.v[r][p], invL.v[p][c]));
            invL.v[r][c] = b.div(b.neg(acc), L.v[r][r]);
          }
          for (int r = 0; r < c; ++r) invL.v[r][c] = b.cf64(0.0);
        }
        for (int c = 0; c < n; ++c)
          for (int r = 0; r < n; ++r) {
            const Value pv = b.sub(b.mul(s.v[r], h.v[c]), invL.v[c][r]);
            bad2 = b.bor(bad2, ir_is_not_finite(b, pv));
            pbuf.v[r][c] = pv;
          }
        for (int i = 0; i < n; ++i)
          bad2 = b.bor(bad2, ir_is_not_finite(b, s.v[i]));
      }
    }
    with_fallback(bad2, [&]() {
      if (record) {
        for (int i = 0; i < n; ++i) {
          b.store((mask & 1u) ? b.neg(s.v[i]) : b.cf64(0.0), scratch_ptr, i * 8,
                  s_tag);
          b.store((mask & 2u) ? s.v[i] : b.cf64(0.0), scratch_ptr, (n + i) * 8,
                  s_tag);
        }
        for (int c = 0; c < n; ++c)
          for (int r = 0; r < n; ++r)
            b.store((mask & 4u) ? pbuf.v[r][c] : b.cf64(0.0), scratch_ptr,
                    (2 * n + r + c * n) * 8, s_tag);
      }
      b.store(logp, out_ptr, 0, out_tag);
    });
  });
  return true;
}

// Inline OP_BOUNDED_{CHOLESKY,MDIVIDE_LEFT_TRI_LOW,MDIVIDE_LEFT_SPD} forward
// using veclift::blas::small_ir DynLoops + StackMat (max_n, max_m <= 16).
template <typename VrunFn, typename InArrFn, typename FallbackFn>
bool emit_bounded_fwd(mj::Builder& b, const KernelSite& site,
                      const KernelSlot& k, Value V_, VrunFn&& vrun,
                      InArrFn&& in_arr, FallbackFn&& with_fallback) {
  if (site.udata || site.scratch_len != 0) return false;
  const bool is_chol = site.opcode == OP_BOUNDED_CHOLESKY;
  const bool is_spd = site.opcode == OP_BOUNDED_MDIVIDE_LEFT_SPD;
  if (is_chol) {
    if (site.idata.size() != 1 || k.n != 2) return false;
  } else if (site.idata.size() != 2 || k.n != 4) {
    return false;
  }
  const int64_t max_n = site.idata[0];
  const int64_t max_m = is_chol ? max_n : site.idata[1];
  if (max_n < 1 || max_n > 16 || max_m < 1 || max_m > 16) return false;
  if (k.in_len[0] != max_n * max_n || k.out_len != max_n * max_m) return false;
  if (!is_chol && k.in_len[1] != max_n * max_m) return false;
  if (!k.in_src[0] &&
      spans_overlap(k.out_off, k.out_len, k.in_off[0], k.in_len[0]))
    return false;
  if (!is_chol && !k.in_src[1] &&
      spans_overlap(k.out_off, k.out_len, k.in_off[1], k.in_len[1]))
    return false;

  const auto [a_ptr, a_tag] = in_arr(0);
  const auto [kd_ptr, kd_tag] = in_arr(is_chol ? 1 : 2);
  const Value kd_raw = b.load(Type::F64, kd_ptr, 0, kd_tag);
  Value k_val = b.ci64(0);
  Value bad_dim = is_bad_bounded_dim(b, kd_raw, max_n, k_val);
  Value m_val = b.ci64(0);
  if (!is_chol) {
    const auto [md_ptr, md_tag] = in_arr(3);
    const Value md_raw = b.load(Type::F64, md_ptr, 0, md_tag);
    bad_dim = b.bor(bad_dim, is_bad_bounded_dim(b, md_raw, max_m, m_val));
  }
  const Value max_nv = b.ci64(max_n);
  const Value max_mv = b.ci64(max_m);
  const Value out_ptr = b.add(V_, b.ci64(k.out_off * 8));
  const mj::MemTag out_tag = vrun(k.out_off, k.out_len);
  const mj::MemTag s_tag = scratch_tag();
  const Value l_buf = b.alloca_(static_cast<uint32_t>(max_n * max_n * 8), 16);
  const Value v_buf = b.alloca_(static_cast<uint32_t>(max_n * 8), 16);
  StackMat A{a_ptr, max_nv, a_tag};
  StackMat L{l_buf, k_val, s_tag};
  StackVec X{v_buf, s_tag};
  const Value z = b.ci64(0);

  with_fallback(bad_dim, [&]() {
    if (is_chol || is_spd) {
      const Value bad_f = emit_potrf_dyn_checked(
          b, k_val, A, L, true, b.cf64(stanli::checks::kConstraintTolerance));
      with_fallback(bad_f, [&]() {
        ir_for(b, z, b.ci64(k.out_len), [&](Value i) {
          ir_store_d(b, b.cf64(0.0), out_ptr, i, out_tag);
        });
        if (is_chol) {
          ir_for(b, z, k_val, [&](Value c) {
            ir_for(b, c, k_val, [&](Value r) {
              ir_store_d(b, L.load(b, r, c), out_ptr, ir_idx2d(b, r, c, max_nv),
                         out_tag);
            });
          });
        } else {
          const auto b_in = in_arr(1);
          const Value b_ptr = b_in.first;
          const mj::MemTag b_tag = b_in.second;
          const DynLoops dl{k_val};
          ir_for(b, z, m_val, [&](Value c) {
            ir_for(b, z, k_val, [&](Value r) {
              X.store(b, r,
                      ir_load_d(b, b_ptr, ir_idx2d(b, r, c, max_nv), b_tag));
            });
            emit_tri_sub(b, dl, L, X, true, false);
            emit_tri_sub(b, dl, L, X, true, true);
            ir_for(b, z, k_val, [&](Value r) {
              ir_store_d(b, X.load(b, r), out_ptr, ir_idx2d(b, r, c, max_nv),
                         out_tag);
            });
          });
        }
      });
    } else {
      const auto b_in = in_arr(1);
      const Value b_ptr = b_in.first;
      const mj::MemTag b_tag = b_in.second;
      const DynLoops dl{k_val};
      ir_for(b, z, b.ci64(k.out_len),
             [&](Value i) { ir_store_d(b, b.cf64(0.0), out_ptr, i, out_tag); });
      ir_for(b, z, m_val, [&](Value c) {
        ir_for(b, z, k_val, [&](Value r) {
          X.store(b, r, ir_load_d(b, b_ptr, ir_idx2d(b, r, c, max_nv), b_tag));
        });
        emit_tri_sub(b, dl, A, X, true, false);
        ir_for(b, z, k_val, [&](Value r) {
          ir_store_d(b, X.load(b, r), out_ptr, ir_idx2d(b, r, c, max_nv),
                     out_tag);
        });
      });
    }
  });
  (void)max_mv;
  return true;
}

}  // namespace small_linalg_emit
}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_JIT_VECLIFT_SMALL_LINALG_HPP
