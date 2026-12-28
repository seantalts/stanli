// Process-once veclift f64v micro-kernels for short_lse (mixture rows) and
// fused_glm_gather (BernoulliLogit, PoissonLog, NormalId, linear predictor).
//
// Zero AOT SIMD flags, zero Eigen/Stan Math headers, zero thread_local
// destructors, fork-safe single-compilation atomic cache keyed by
// veclift::fork_epoch() (hot path checks veclift::epoch_now()).
#include <stanli/jit_env.hpp>
#include <stanli/jit_fused_kernels.hpp>
#include <stanli/block_math_prim.hpp>
#include <stanli/short_lse.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(STANLI_HAS_JIT) && !defined(__wasm__)
#define STANLI_JIT_FUSED_BACKEND 1
#include <veclift/cache.hpp>
#include <veclift/codegen.hpp>
#include <veclift/exec.hpp>
#include <veclift/ir.hpp>
#include <veclift/loop.hpp>
#include <veclift/math.hpp>
#include <veclift/target.hpp>
#endif

namespace stanli {
namespace jit_fused {

namespace {

#ifdef STANLI_JIT_FUSED_BACKEND

// Matches block_math::madd's FMA choice so bit-exact kernels (short_lse,
// NormalId, NegBinomial2Log, poisson_log_block) stay bit-identical to the C++
// reference.
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
constexpr bool kBlockMathHasFma = true;
#else
constexpr bool kBlockMathHasFma = false;
#endif

bool jit_disabled_by_env(uint64_t epoch) noexcept {
  static std::atomic<uint64_t> g_env_cache{0};
  return jit_env::subsystem_disabled(
      g_env_cache, epoch, "STANLI_DISABLE_JIT_FUSED", "STANLI_NO_JIT_FUSED");
}

namespace mj = ::veclift;

// Runtime helpers called only on cold/rare paths.
double helper_poisson_exp(double x) noexcept {
  return std::fabs(x) <= 700.0 ? block_math::exp_tab(x) : std::exp(x);
}
void helper_poisson_fixup(const double* eta, const double* al, const int32_t* y,
                          double* lp, double* d, int64_t m) noexcept {
  for (int64_t i = 0; i < m; ++i) {
    const double th = eta[i] + al[i];
    if (!(std::fabs(th) <= 700.0)) {
      const double e = std::exp(th);
      const double yd = static_cast<double>(y[i]);
      lp[i] = yd * th - e;
      d[i] = yd - e;
    }
  }
}
double helper_log(double x) noexcept { return std::log(x); }
// Resolve direct libm pointers (avoids trampoline call frames).
using UnaryD = double (*)(double);
const UnaryD kLibmLog = static_cast<UnaryD>(&std::log);
const UnaryD kLibmLog1p = static_cast<UnaryD>(&std::log1p);

double helper_short_lse_row(const double* x, int64_t K) noexcept {
  return ir::short_lse_row(x, K);
}

void helper_short_lse_pullback_rows(const double* x, int64_t rs, int64_t K,
                                    int64_t R, const double* y, const double* t,
                                    double* c) noexcept {
  for (int64_t r = 0; r < R; ++r) {
    const double* xr = x + r * rs;
    const double yr = y[r];
    const double tr = t[r];
    double* cr = c + r * rs;
    for (int64_t k = 0; k < K; ++k) cr[k] += tr * ir::lse_exp(xr[k] - yr);
  }
}

// --- Function pointer types ------------------------------------------------

using ShortLseRowsFn = void (*)(const double* x, int64_t rs_bytes, int64_t R,
                                double* out,
                                const block_math::ExpTabEntry* tab);
using ShortLsePullbackFn = void (*)(const double* x, int64_t rs_bytes,
                                    int64_t R, const double* y, const double* t,
                                    double* c,
                                    const block_math::ExpTabEntry* tab);
using GlmEtaFn = void (*)(const double* X_col, int64_t ldX_bytes, int64_t K,
                          int64_t m, const double* beta, double* eta);
using BernoulliBlockFn = int (*)(const double* yt, const double* sign,
                                 double* lp, double* d, int64_t m,
                                 const double* const* x_cols, int do_sums,
                                 double* lps4, double* ds4, double* cols_pair2);
using BernoulliK1Fn = int (*)(const double* yt, const double* sign, double* lp,
                              double* d, int64_t m, const double* x0,
                              int64_t inner8_end, int do_sums, double* lps4,
                              double* ds4, double* p8);
using PoissonBlockFn = void (*)(const double* eta, const double* al,
                                const int32_t* y, double* lp, double* d,
                                int64_t m, const block_math::ExpTabEntry* tab);
using NormalBlockFn = void (*)(const double* y, const double* eta,
                               const double* al, double inv_sigma, double* lp,
                               double* d, int64_t m);

struct CacheEntry {
  mj::OwnedExecSlab slab{};
  GlmEtaFn glm_eta = nullptr;
  BernoulliBlockFn bern[9]{};
  BernoulliK1Fn bern_k1 = nullptr;
  PoissonBlockFn pois = nullptr;
  NormalBlockFn norm = nullptr;
  Info info{};

  CacheEntry() = default;
  CacheEntry(const CacheEntry&) = delete;
  CacheEntry& operator=(const CacheEntry&) = delete;
};

struct LseKEntry {
  mj::OwnedExecSlab slab{};
  ShortLseRowsFn fwd = nullptr;
  ShortLsePullbackFn bwd = nullptr;

  LseKEntry() = default;
  LseKEntry(const LseKEntry&) = delete;
  LseKEntry& operator=(const LseKEntry&) = delete;
};

mj::OnceCache<CacheEntry> g_cache;
mj::OnceCache<LseKEntry> g_lse_k[9]{};

// --- Shared veclift IR math helpers ----------------------------------------

inline mj::Value mv_splat(mj::Builder& b, int64_t v) {
  return b.bitcast(b.splat(b.ci64(v)), mj::Type::MV);
}

inline mj::Value load_at(mj::Builder& b, mj::Type ty, mj::Value base,
                         mj::Value off, int32_t disp, mj::MemTag tag) {
  return b.load(ty, b.add(base, off), disp, tag);
}

inline mj::Sig make_i64_sig(mj::Type ret, size_t n, uint32_t ptr_args,
                            size_t override_idx = ~size_t{0},
                            mj::Type override_ty = mj::Type::I64) {
  std::vector<mj::Type> args(n, mj::Type::I64);
  if (override_idx < n) args[override_idx] = override_ty;
  return mj::Sig{ret, std::move(args), ptr_args};
}

template <class Body>
void emit_range_loop(mj::Builder& b, mj::Block hdr, mj::Value limit,
                     mj::Block exit_blk, Body&& body) {
  const mj::Block loop = b.block();
  b.set_block(hdr);
  const mj::Value i = b.param(hdr, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, i, limit), loop, {}, exit_blk, {});
  b.set_block(loop);
  body(i);
  b.br(hdr, {b.add(i, b.ci64(1))});
}

inline void store_at(mj::Builder& b, mj::Value v, mj::Value base, mj::Value off,
                     int32_t disp, mj::MemTag tag) {
  b.store(v, b.add(base, off), disp, tag);
}

std::vector<mj::Value> block_params(mj::Builder& b, mj::Block blk, size_t n) {
  std::vector<mj::Value> out(n);
  for (size_t k = 0; k < n; ++k) out[k] = b.param(blk, static_cast<int>(k));
  return out;
}

// 2x-unrolled then 1x vector loop over [0, m) accumulating !(in) into an MV
// mask. `emit_pair(i)` emits 2 vectors (at disp 0 and lanes*8) and returns
// (in0 & in1); `emit_one(i)` emits 1 vector and returns in. Returns
// (remaining index, accumulated outside mask) at the end of `exit_blk`.
template <class EmitPair, class EmitOne>
std::pair<mj::Value, mj::Value> emit_unrolled2_in_range(mj::Builder& b,
                                                        int lanes, mj::Value m,
                                                        EmitPair&& emit_pair,
                                                        EmitOne&& emit_one) {
  const mj::Value all_ones_mv = mv_splat(b, -1);
  const mj::Value zero_mv = mv_splat(b, 0);
  const mj::Block v2hdr = b.block({mj::Type::I64, mj::Type::MV});
  const mj::Block v2body = b.block();
  const mj::Block vhdr = b.block({mj::Type::I64, mj::Type::MV});
  const mj::Block vbody = b.block();
  const mj::Block exit_blk = b.block();

  b.br(v2hdr, {b.ci64(0), zero_mv});
  b.set_block(v2hdr);
  const mj::Value i2 = b.param(v2hdr, 0);
  const mj::Value out2 = b.param(v2hdr, 1);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i2, b.ci64(2 * lanes)), m), v2body, {},
            vhdr, {i2, out2});

  b.set_block(v2body);
  const mj::Value both_in = emit_pair(i2);
  b.br(v2hdr, {b.add(i2, b.ci64(2 * lanes)),
               b.bor(out2, b.bxor(both_in, all_ones_mv))});

  b.set_block(vhdr);
  const mj::Value i = b.param(vhdr, 0);
  const mj::Value out1 = b.param(vhdr, 1);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i, b.ci64(lanes)), m), vbody, {},
            exit_blk, {});

  b.set_block(vbody);
  const mj::Value in = emit_one(i);
  b.br(vhdr, {b.add(i, b.ci64(lanes)), b.bor(out1, b.bxor(in, all_ones_mv))});

  b.set_block(exit_blk);
  return {i, out1};
}

inline mj::Value emit_madd(mj::Builder& b, bool use_fma, mj::Value a,
                           mj::Value c, mj::Value d) {
  return use_fma ? b.fma(a, c, d, mj::FmaKind::MulAdd) : b.add(b.mul(a, c), d);
}

// Exact vector form of block_math::exp_tab(x) for |x| <= 700.
// Delegates to canonical veclift::math::MathEmitter (bit-exact; uses native
// AVX2 vgatherqpd/vpgatherqq on x86-64).
mj::Value emit_exp_tab(mj::Builder& b, const mj::Target& target, mj::Value x,
                       mj::Value tab_ptr, mj::MemTag tag_tab, bool use_fma) {
  return mj::math::MathEmitter::vec(b, target.f64_lanes(), use_fma)
      .exp_tab(x, tab_ptr, tag_tab);
}

// Pure-ALU vector form of block_math::exp_normal(x) for |x| <= 700.
mj::Value emit_exp_normal(mj::Builder& b, mj::Value x, bool use_fma) {
  return mj::math::MathEmitter::vec(b, 0, use_fma).exp_normal(x);
}

// Vector lse_exp: returns 0 where d < -746, exp_tab where |d| <= 700,
// placeholder elsewhere, and sets `special_mask` where !(|d| <= 700) &&
// !(d < -746).
mj::Value emit_lse_exp_vec(mj::Builder& b, const mj::Target& target,
                           mj::Value d, mj::Value tab_ptr, mj::MemTag tag_tab,
                           bool use_fma, mj::Value& special_mask) {
  namespace mt = mj::math_tables;
  const auto me = mj::math::MathEmitter::vec(b, target.f64_lanes(), use_fma);
  const mj::Value c700 = me.fconst(mt::kExpTabMaxAbs);
  const mj::Value cn746 = me.fconst(-746.0);
  const mj::Value zero = me.fconst(0.0);
  const mj::Value in = b.cmp(mj::Cond::Le, b.abs(d), c700);
  const mj::Value is_zero = b.cmp(mj::Cond::Lt, d, cn746);
  const mj::Value all_ones = mv_splat(b, -1);
  special_mask = b.bxor(b.bor(in, is_zero), all_ones);
  const mj::Value d_safe = me.sel(in, d, zero);
  const mj::Value y = me.exp_tab(d_safe, tab_ptr, tag_tab);
  return me.sel(is_zero, zero, y);
}

// Fused dual-fdiv Bernoulli-logit GLM element kernel:
// issues log1p's f/(2+f) and d's num/(1+u) back-to-back.
void emit_bern_lp_d_vec(mj::Builder& b, mj::Value y, mj::Value u, mj::Value sg,
                        bool use_fma, mj::Value& lp, mj::Value& dv) {
  namespace mt = mj::math_tables;
  const auto me = mj::math::MathEmitter::vec(b, 0, use_fma);
  const mj::Value one = me.fconst(1.0);
  const mj::Value zero = me.fconst(0.0);
  const mj::Value half = me.fconst(0.5);
  const mj::Value two = me.fconst(2.0);
  const mj::Value u1 = b.add(one, u);
  const mj::Value neg = b.cmp(mj::Cond::Lt, y, zero);
  const mj::Value big = b.cmp(mj::Cond::Ge, u1, me.fconst(mt::kLog1pUnitSqrt2));
  const mj::Value f = me.sel(big, b.sub(b.mul(half, u1), one), u);
  const mj::Value s = b.div(f, b.add(two, f));
  const mj::Value q_d = b.div(me.sel(neg, one, u), u1);

  const mj::Value k = me.sel(big, one, zero);
  const mj::Value c = me.sel(
      big, b.mul(b.sub(u, b.sub(u1, one)), me.fconst(mt::kLog1pUnitCorrScale)),
      zero);
  const mj::Value kl_lo = b.add(b.mul(k, me.fconst(mt::kLn2Lo)), c);
  const mj::Value l = me.log1p_fdlibm_poly(f, s, k, kl_lo);
  lp = me.sel(neg, b.sub(y, l), b.neg(l));
  dv = b.mul(sg, q_d);
}

using mj::loop::load_strided_col;
using mj::loop::store_strided_col;

// --- 1. short_lse_rows (two-phase tile, K in 2..8) -------------------------

bool build_short_lse_rows(const mj::Target& target, int K, mj::Code& code,
                          std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = kBlockMathHasFma && target.has_fma;
  constexpr int64_t kTile = 64;

  mj::Function fn;
  const mj::Sig sig = make_i64_sig(mj::Type::Void, 5, 0b11001);
  mj::Builder b(fn, lanes, sig);

  const mj::Value x_base = b.arg(0);
  const mj::Value rs_bytes = b.arg(1);
  const mj::Value R = b.arg(2);
  const mj::Value out_base = b.arg(3);
  const mj::Value tab = b.arg(4);

  const mj::MemTag tag_x{1, true}, tag_out{2}, tag_tab{3, true, true}, tag_m{4},
      tag_s{5};

  const mj::Value m_buf = b.alloca_(static_cast<uint32_t>(kTile * 8), 16);
  const mj::Value s_buf = b.alloca_(static_cast<uint32_t>(kTile * 8), 16);

  const mj::Value step_bytes = b.mul(rs_bytes, b.ci64(lanes));
  const mj::Value inf_v =
      b.splat(b.cf64(std::numeric_limits<double>::infinity()));
  const mj::Value neg_one_v = b.splat(b.cf64(-1.0));
  const mj::Value all_ones_mv = mv_splat(b, -1);

  const mj::Block tile_hdr =
      b.block({mj::Type::I64, mj::Type::I64, mj::Type::I64});
  const mj::Block tile_body = b.block();
  const mj::Block p1_vhdr = b.block({mj::Type::I64, mj::Type::I64});
  const mj::Block p1_vbody = b.block();
  const mj::Block p1_thdr = b.block({mj::Type::I64, mj::Type::I64});
  const mj::Block p1_tbody = b.block();
  const mj::Block p2_hdr = b.block({mj::Type::I64, mj::Type::I64});
  const mj::Block p2_body = b.block();
  const mj::Block p2_fast = b.block();
  const mj::Block p2_cold = b.block();
  const mj::Block p2_next = b.block({mj::Type::F64});
  const mj::Block tile_next = b.block();
  const mj::Block done = b.block();

  b.set_cold(p2_cold);

  b.br(tile_hdr, {b.ci64(0), x_base, out_base});

  b.set_block(tile_hdr);
  const mj::Value r0 = b.param(tile_hdr, 0);
  const mj::Value xt = b.param(tile_hdr, 1);
  const mj::Value outt = b.param(tile_hdr, 2);
  b.br_cond(b.cmp(mj::Cond::Lt, r0, R), tile_body, {}, done, {});

  b.set_block(tile_body);
  const mj::Value rem = b.sub(R, r0);
  const mj::Value tile_n =
      b.select(b.cmp(mj::Cond::Lt, rem, b.ci64(kTile)), rem, b.ci64(kTile));
  b.br(p1_vhdr, {b.ci64(0), xt});

  // Phase 1 (vector): zero C calls, pure F64V registers.
  b.set_block(p1_vhdr);
  const mj::Value p1_r = b.param(p1_vhdr, 0);
  const mj::Value p1_xp = b.param(p1_vhdr, 1);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(p1_r, b.ci64(lanes)), tile_n), p1_vbody,
            {}, p1_thdr, {p1_r, p1_xp});

  b.set_block(p1_vbody);
  mj::Value xv[8];
  for (int k = 0; k < K; ++k)
    xv[k] = load_strided_col(b, lanes, p1_xp, rs_bytes, k, tag_x);
  mj::Value mv = xv[0];
  for (int k = 1; k < K; ++k)
    mv = b.vselect(b.cmp(mj::Cond::Gt, xv[k], mv), xv[k], mv);

  mj::Value any_sp = mv_splat(b, 0);
  mj::Value ev[8];
  for (int k = 0; k < K; ++k) {
    mj::Value sp;
    const mj::Value dk = b.sub(xv[k], mv);
    ev[k] = emit_lse_exp_vec(b, target, dk, tab, tag_tab, use_fma, sp);
    any_sp = b.bor(any_sp, sp);
  }
  const mj::Value m_ok = b.cmp(mj::Cond::Lt, b.abs(mv), inf_v);
  const mj::Value bad = b.bor(b.bxor(m_ok, all_ones_mv), any_sp);
  mj::Value sv;
  if (K == 2) {
    sv = b.vselect(b.cmp(mj::Cond::Gt, xv[1], xv[0]), ev[0], ev[1]);
  } else {
    sv = ev[0];
    for (int k = 1; k < K; ++k) sv = b.add(sv, ev[k]);
  }
  sv = b.vselect(bad, neg_one_v, sv);
  const mj::Value buf_off = b.shl(p1_r, b.ci64(3));
  b.store(mv, b.add(m_buf, buf_off), 0, tag_m);
  b.store(sv, b.add(s_buf, buf_off), 0, tag_s);
  b.br(p1_vhdr, {b.add(p1_r, b.ci64(lanes)), b.add(p1_xp, step_bytes)});

  // Phase 1 tail (remaining 0..lanes-1 rows): mark sentinel for Phase 2.
  b.set_block(p1_thdr);
  const mj::Value tr = b.param(p1_thdr, 0);
  const mj::Value txp = b.param(p1_thdr, 1);
  b.br_cond(b.cmp(mj::Cond::Lt, tr, tile_n), p1_tbody, {}, p2_hdr,
            {b.ci64(0), xt});

  b.set_block(p1_tbody);
  b.store_idx(b.cf64(-1.0), s_buf, tr, 3, tag_s);
  b.br(p1_thdr, {b.add(tr, b.ci64(1)), b.add(txp, rs_bytes)});

  // Phase 2: log/log1p over tile_n rows (cold fallback for sentinel).
  b.set_block(p2_hdr);
  const mj::Value r2 = b.param(p2_hdr, 0);
  const mj::Value xp2 = b.param(p2_hdr, 1);
  b.br_cond(b.cmp(mj::Cond::Lt, r2, tile_n), p2_body, {}, tile_next, {});

  b.set_block(p2_body);
  const mj::Value sr = b.load_idx(mj::Type::F64, s_buf, r2, 3, tag_s);
  b.br_cond(b.cmp(mj::Cond::Ge, sr, b.cf64(0.0)), p2_fast, {}, p2_cold, {});

  b.set_block(p2_fast);
  const mj::Value mr = b.load_idx(mj::Type::F64, m_buf, r2, 3, tag_m);
  const mj::Value lr = b.call(K == 2 ? reinterpret_cast<const void*>(kLibmLog1p)
                                     : reinterpret_cast<const void*>(kLibmLog),
                              mj::sig_of(&helper_log), {sr}, true);
  b.br(p2_next, {b.add(mr, lr)});

  b.set_block(p2_cold);
  const mj::Value cr =
      b.call(reinterpret_cast<const void*>(&helper_short_lse_row),
             mj::sig_of(&helper_short_lse_row), {xp2, b.ci64(K)}, false);
  b.br(p2_next, {cr});

  b.set_block(p2_next);
  const mj::Value out_v = b.param(p2_next, 0);
  b.store_idx(out_v, outt, r2, 3, tag_out);
  b.br(p2_hdr, {b.add(r2, b.ci64(1)), b.add(xp2, rs_bytes)});

  b.set_block(tile_next);
  const mj::Value tile_x_adv = b.mul(tile_n, rs_bytes);
  b.br(tile_hdr, {b.add(r0, tile_n), b.add(xt, tile_x_adv),
                  b.add(outt, b.shl(tile_n, b.ci64(3)))});

  b.set_block(done);
  b.ret();
  return mj::compile(fn, target, code, err);
}

// --- 3. short_lse_rows_pullback (single fused loop, K in 2..8) -------------

bool build_short_lse_pullback(const mj::Target& target, int K, mj::Code& code,
                              std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = kBlockMathHasFma && target.has_fma;

  mj::Function fn;
  const mj::Sig sig = make_i64_sig(mj::Type::Void, 7, 0b1111001);
  mj::Builder b(fn, lanes, sig);

  const mj::Value x_base = b.arg(0);
  const mj::Value rs_bytes = b.arg(1);
  const mj::Value R = b.arg(2);
  const mj::Value y_base = b.arg(3);
  const mj::Value t_base = b.arg(4);
  const mj::Value c_base = b.arg(5);
  const mj::Value tab = b.arg(6);

  const mj::MemTag tag_x{1, true}, tag_y{2, true}, tag_t{3, true}, tag_c{4},
      tag_tab{5, true, true};

  const mj::Value step_bytes = b.mul(rs_bytes, b.ci64(lanes));
  const mj::Value step_vec_bytes = b.ci64(lanes * 8);

  std::vector<mj::Type> store_params(static_cast<size_t>(K), mj::Type::F64V);

  const mj::Block vhdr = b.block({mj::Type::I64, mj::Type::I64, mj::Type::I64,
                                  mj::Type::I64, mj::Type::I64});
  const mj::Block vbody = b.block();
  const mj::Block vcold = b.block();
  const mj::Block vstore = b.block(store_params);
  const mj::Block tail = b.block({mj::Type::I64, mj::Type::I64, mj::Type::I64,
                                  mj::Type::I64, mj::Type::I64});
  const mj::Block done = b.block();

  b.set_cold(vcold);

  b.br(vhdr, {b.ci64(0), x_base, y_base, t_base, c_base});

  b.set_block(vhdr);
  const auto vp = block_params(b, vhdr, 5);
  const mj::Value r = vp[0], xp = vp[1], yp = vp[2], tp = vp[3], cp = vp[4];
  auto br_vhdr_next = [&]() {
    b.br(vhdr, {b.add(r, b.ci64(lanes)), b.add(xp, step_bytes),
                b.add(yp, step_vec_bytes), b.add(tp, step_vec_bytes),
                b.add(cp, step_bytes)});
  };
  b.br_cond(b.cmp(mj::Cond::Le, b.add(r, b.ci64(lanes)), R), vbody, {}, tail,
            vp);

  b.set_block(vbody);
  const mj::Value yv = b.load(mj::Type::F64V, yp, 0, tag_y);
  const mj::Value tv = b.load(mj::Type::F64V, tp, 0, tag_t);
  std::vector<mj::Value> ev(static_cast<size_t>(K));
  mj::Value any_sp = mv_splat(b, 0);
  for (int k = 0; k < K; ++k) {
    const mj::Value xv = load_strided_col(b, lanes, xp, rs_bytes, k, tag_x);
    const mj::Value dk = b.sub(xv, yv);
    mj::Value sp;
    ev[static_cast<size_t>(k)] =
        emit_lse_exp_vec(b, target, dk, tab, tag_tab, use_fma, sp);
    any_sp = b.bor(any_sp, sp);
  }
  // Drop dk before branching: on rare special lanes, vcold runs the exact
  // scalar fallback before c is modified (cuts live regs from 2K+3 to K+3).
  b.br_cond(b.any(any_sp), vcold, {}, vstore, ev);

  b.set_block(vcold);
  const mj::Value rs_elems_c = b.ashr(rs_bytes, b.ci64(3));
  b.call(reinterpret_cast<const void*>(&helper_short_lse_pullback_rows),
         mj::sig_of(&helper_short_lse_pullback_rows),
         {xp, rs_elems_c, b.ci64(K), b.ci64(lanes), yp, tp, cp}, false);
  br_vhdr_next();

  b.set_block(vstore);
  for (int k = 0; k < K; ++k) {
    const mj::Value ek = b.param(vstore, k);
    const mj::Value cv = load_strided_col(b, lanes, cp, rs_bytes, k, tag_c);
    // Exact non-FMA form matching short_lse.hpp:95 (-ffp-contract=off).
    const mj::Value cv_new = b.add(cv, b.mul(tv, ek));
    store_strided_col(b, lanes, cv_new, cp, rs_bytes, k, tag_c);
  }
  br_vhdr_next();

  b.set_block(tail);
  const auto tp_v = block_params(b, tail, 5);
  const mj::Value trem = b.sub(R, tp_v[0]);
  const mj::Block tail_call = b.block();
  b.br_cond(b.cmp(mj::Cond::Gt, trem, b.ci64(0)), tail_call, {}, done, {});

  b.set_block(tail_call);
  const mj::Value rs_elems = b.ashr(rs_bytes, b.ci64(3));
  b.call(reinterpret_cast<const void*>(&helper_short_lse_pullback_rows),
         mj::sig_of(&helper_short_lse_pullback_rows),
         {tp_v[1], rs_elems, b.ci64(K), trem, tp_v[2], tp_v[3], tp_v[4]},
         false);
  b.br(done);

  b.set_block(done);
  b.ret();
  return mj::compile(fn, target, code, err);
}

// --- 4. glm_block_eta (column-major panels of 32 columns) ------------------

bool build_glm_eta(const mj::Target& target, mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = kBlockMathHasFma && target.has_fma;
  constexpr int64_t kColPanel = 32;
  const int strip = 4 * lanes;  // 8 on NEON W=2, 16 on AVX2 W=4

  mj::Function fn;
  const mj::Sig sig = make_i64_sig(mj::Type::Void, 6, 0b110001);
  mj::Builder b(fn, lanes, sig);

  const mj::Value X = b.arg(0);
  const mj::Value ldX_bytes = b.arg(1);
  const mj::Value K = b.arg(2);
  const mj::Value m = b.arg(3);
  const mj::Value beta = b.arg(4);
  const mj::Value eta = b.arg(5);

  const mj::MemTag tag_x{1, true}, tag_b{2, true}, tag_e{3};

  const mj::Block k0_hdr = b.block({mj::Type::I64});
  const mj::Block k0_body = b.block();
  const mj::Block s4_hdr = b.block({mj::Type::I64});
  const mj::Block s1_hdr = b.block({mj::Type::I64});
  const mj::Block sc_hdr = b.block({mj::Type::I64});
  const mj::Block done = b.block();

  b.br(k0_hdr, {b.ci64(0)});

  b.set_block(k0_hdr);
  const mj::Value k0 = b.param(k0_hdr, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, k0, K), k0_body, {}, done, {});

  b.set_block(k0_body);
  const mj::Value k0_plus = b.add(k0, b.ci64(kColPanel));
  const mj::Value k1 = b.select(b.cmp(mj::Cond::Lt, k0_plus, K), k0_plus, K);
  const mj::Value is_first = b.cmp(mj::Cond::Eq, k0, b.ci64(0));
  const mj::Value x_k0_base = b.add(X, b.mul(k0, ldX_bytes));
  b.br(s4_hdr, {b.ci64(0)});

  auto emit_eta_loop = [&](mj::Block hdr, mj::Block next_hdr,
                           mj::Value next_arg, int nv, int64_t step,
                           mj::Type ty, bool scalar, bool pass_i) {
    std::vector<mj::Type> st_types(static_cast<size_t>(nv), ty);
    std::vector<mj::Type> kh_types{mj::Type::I64, mj::Type::I64};
    kh_types.insert(kh_types.end(), st_types.begin(), st_types.end());
    const mj::Block body = b.block();
    const mj::Block init0 = b.block();
    const mj::Block load = b.block();
    const mj::Block khdr = b.block(kh_types);
    const mj::Block kbody = b.block();
    const mj::Block store = b.block(st_types);
    const auto splat_if = [&](mj::Value v) { return scalar ? v : b.splat(v); };

    b.set_block(hdr);
    const mj::Value i = b.param(hdr, 0);
    const mj::Value cond = scalar
                               ? b.cmp(mj::Cond::Lt, i, m)
                               : b.cmp(mj::Cond::Le, b.add(i, b.ci64(step)), m);
    b.br_cond(cond, body, {}, next_hdr, {pass_i ? i : next_arg});

    b.set_block(body);
    const mj::Value i_bytes = b.shl(i, b.ci64(3));
    const mj::Value e_ptr = b.add(eta, i_bytes);
    const mj::Value x_ptr = b.add(x_k0_base, i_bytes);
    b.br_cond(is_first, init0, {}, load, {});

    b.set_block(init0);
    const mj::Value b0 = splat_if(b.load(mj::Type::F64, beta, 0, tag_b));
    std::vector<mj::Value> iargs{b.ci64(1), b.add(x_ptr, ldX_bytes)};
    for (int j = 0; j < nv; ++j)
      iargs.push_back(b.mul(b.load(ty, x_ptr, j * lanes * 8, tag_x), b0));
    b.br(khdr, iargs);

    b.set_block(load);
    std::vector<mj::Value> largs{k0, x_ptr};
    for (int j = 0; j < nv; ++j)
      largs.push_back(b.load(ty, e_ptr, j * lanes * 8, tag_e));
    b.br(khdr, largs);

    b.set_block(khdr);
    const mj::Value k = b.param(khdr, 0);
    const mj::Value xk = b.param(khdr, 1);
    std::vector<mj::Value> accs;
    for (int j = 0; j < nv; ++j) accs.push_back(b.param(khdr, 2 + j));
    b.br_cond(b.cmp(mj::Cond::Lt, k, k1), kbody, {}, store, accs);

    b.set_block(kbody);
    const mj::Value bk = splat_if(b.load_idx(mj::Type::F64, beta, k, 3, tag_b));
    std::vector<mj::Value> nargs{b.add(k, b.ci64(1)), b.add(xk, ldX_bytes)};
    for (int j = 0; j < nv; ++j)
      nargs.push_back(emit_madd(
          b, use_fma, b.load(ty, xk, j * lanes * 8, tag_x), bk, accs[j]));
    b.br(khdr, nargs);

    b.set_block(store);
    for (int j = 0; j < nv; ++j)
      b.store(b.param(store, j), e_ptr, j * lanes * 8, tag_e);
    b.br(hdr, {b.add(i, b.ci64(step))});
  };

  emit_eta_loop(s4_hdr, s1_hdr, {}, 4, strip, mj::Type::F64V, false, true);
  emit_eta_loop(s1_hdr, sc_hdr, {}, 1, lanes, mj::Type::F64V, false, true);
  emit_eta_loop(sc_hdr, k0_hdr, k1, 1, 1, mj::Type::F64, true, false);

  b.set_block(done);
  b.ret();
  return mj::compile(fn, target, code, err);
}

// --- Shared Bernoulli-logit IR loop builders -------------------------------

// Loop 1: exp_pass: u[i] = exp_normal(-min(|yt[i]|, 20)) into d[i].
// Pure ALU (zero table loads), 2x unrolled to overlap Estrin chains, b.any
// hoisted out of the vector loops. Returns any_outside at end of e_done.
mj::Value emit_bern_exp_pass(mj::Builder& b, int lanes, bool use_fma,
                             mj::Value yt, mj::Value d, mj::Value m,
                             mj::MemTag tag_yt, mj::MemTag tag_d,
                             bool use_exp_tab = false) {
  constexpr double kCutoff = 20.0;
  const mj::Value cut_v = b.splat(b.cf64(kCutoff));
  const mj::Value tab_ptr =
      use_exp_tab ? b.ci64(static_cast<int64_t>(
                        reinterpret_cast<uintptr_t>(mj::math_tables::kExpTab)))
                  : mj::Value{};
  const mj::MemTag tag_tab{15, true, true};
  auto emit_exp = [&](mj::Value x) {
    return use_exp_tab ? mj::math::MathEmitter::vec(b, lanes, use_fma)
                             .exp_tab_no_tail(x, tab_ptr, tag_tab)
                       : emit_exp_normal(b, x, use_fma);
  };

  const auto [ei, eout] = emit_unrolled2_in_range(
      b, lanes, m,
      [&](mj::Value e2i) {
        const mj::Value e2off = b.shl(e2i, b.ci64(3));
        const mj::Value av0 =
            b.abs(load_at(b, mj::Type::F64V, yt, e2off, 0, tag_yt));
        const mj::Value av1 =
            b.abs(load_at(b, mj::Type::F64V, yt, e2off, lanes * 8, tag_yt));
        const mj::Value in0 = b.cmp(mj::Cond::Le, av0, cut_v);
        const mj::Value in1 = b.cmp(mj::Cond::Le, av1, cut_v);
        const mj::Value ac0 = b.vselect(in0, av0, cut_v);
        const mj::Value ac1 = b.vselect(in1, av1, cut_v);
        const mj::Value uv0 = emit_exp(b.neg(ac0));
        const mj::Value uv1 = emit_exp(b.neg(ac1));
        store_at(b, uv0, d, e2off, 0, tag_d);
        store_at(b, uv1, d, e2off, lanes * 8, tag_d);
        return b.band(in0, in1);
      },
      [&](mj::Value ei1) {
        const mj::Value eoff = b.shl(ei1, b.ci64(3));
        const mj::Value av =
            b.abs(load_at(b, mj::Type::F64V, yt, eoff, 0, tag_yt));
        const mj::Value in = b.cmp(mj::Cond::Le, av, cut_v);  // false for NaN
        const mj::Value ac = b.vselect(in, av, cut_v);
        store_at(b, emit_exp(b.neg(ac)), d, eoff, 0, tag_d);
        return in;
      });

  const mj::Block e_thdr = b.block({mj::Type::I64, mj::Type::I32});
  const mj::Block e_tbody = b.block();
  const mj::Block e_done = b.block({mj::Type::I32});
  b.br(e_thdr, {ei, b.any(eout)});

  b.set_block(e_thdr);
  const mj::Value eti = b.param(e_thdr, 0);
  const mj::Value etout = b.param(e_thdr, 1);
  b.br_cond(b.cmp(mj::Cond::Lt, eti, m), e_tbody, {}, e_done, {etout});

  b.set_block(e_tbody);
  const mj::Value as = b.abs(b.load_idx(mj::Type::F64, yt, eti, 3, tag_yt));
  const mj::Value ins = b.cmp(mj::Cond::Le, as, b.cf64(kCutoff));
  const mj::Value acs = b.select(ins, as, b.cf64(kCutoff));
  const mj::Value us = emit_exp(b.splat(b.neg(acs)));
  b.store_idx(b.extract(us, 0), d, eti, 3, tag_d);
  b.br(e_thdr, {b.add(eti, b.ci64(1)), b.bor(etout, b.bxor(ins, b.ci32(1)))});

  b.set_block(e_done);
  return b.param(e_done, 0);
}

struct BernTags {
  mj::MemTag yt{1, true, false};
  mj::MemTag sg{2, true, false};
  mj::MemTag lp{3, false, false};
  mj::MemTag d{4, false, false};
  mj::MemTag x{5, true, false};
  mj::MemTag sum{7, false, false};
};

void emit_bern_lp_d_step(mj::Builder& b, bool use_fma, mj::Value yt,
                         mj::Value sign, mj::Value lp, mj::Value d,
                         mj::Value off, int32_t disp, const BernTags& tags,
                         mj::Value& lv, mj::Value& dv) {
  emit_bern_lp_d_vec(b, load_at(b, mj::Type::F64V, yt, off, disp, tags.yt),
                     load_at(b, mj::Type::F64V, d, off, disp, tags.d),
                     load_at(b, mj::Type::F64V, sign, off, disp, tags.sg),
                     use_fma, lv, dv);
  store_at(b, lv, lp, off, disp, tags.lp);
  store_at(b, dv, d, off, disp, tags.d);
}

void emit_bern_scalar_lp_d_loop(mj::Builder& b, bool use_fma, mj::Block hdr,
                                mj::Value yt, mj::Value sign, mj::Value lp,
                                mj::Value d, mj::Value m, const BernTags& tags,
                                int32_t ret_val) {
  const mj::Block done = b.block();
  emit_range_loop(b, hdr, m, done, [&](mj::Value i) {
    mj::Value lv, dv;
    emit_bern_lp_d_vec(b, b.splat(b.load_idx(mj::Type::F64, yt, i, 3, tags.yt)),
                       b.splat(b.load_idx(mj::Type::F64, d, i, 3, tags.d)),
                       b.splat(b.load_idx(mj::Type::F64, sign, i, 3, tags.sg)),
                       use_fma, lv, dv);
    b.store_idx(b.extract(lv, 0), lp, i, 3, tags.lp);
    b.store_idx(b.extract(dv, 0), d, i, 3, tags.d);
  });
  b.set_block(done);
  b.ret(b.ci32(ret_val));
}

void load_bern_lps_ds(mj::Builder& b, int lanes, mj::Value lps4, mj::Value ds4,
                      mj::MemTag tag_sum, std::vector<mj::Value>& dst) {
  const int n = (lanes == 4) ? 1 : 2;
  for (mj::Value ptr : {lps4, ds4})
    for (int j = 0; j < n; ++j)
      dst.push_back(b.load(mj::Type::F64V, ptr, j * 16, tag_sum));
}

void store_bern_lps_ds(mj::Builder& b, int lanes, mj::Block blk, mj::Value lps4,
                       mj::Value ds4, mj::MemTag tag_sum) {
  const int n = (lanes == 4) ? 1 : 2;
  int idx = 1;
  for (mj::Value ptr : {lps4, ds4})
    for (int j = 0; j < n; ++j)
      b.store(b.param(blk, idx++), ptr, j * 16, tag_sum);
}

void emit_bern_redux4_step(mj::Builder& b, int lanes, bool use_fma,
                           mj::Value yt, mj::Value sign, mj::Value lp,
                           mj::Value d, mj::Value off, const BernTags& tags,
                           const std::vector<mj::Value>& cur,
                           std::vector<mj::Value>& nxt, mj::Value ds_out[2]) {
  const int n = (lanes == 4) ? 1 : 2;
  mj::Value lv[2];
  for (int j = 0; j < n; ++j)
    emit_bern_lp_d_step(b, use_fma, yt, sign, lp, d, off, j * 16, tags, lv[j],
                        ds_out[j]);
  for (int j = 0; j < n; ++j) nxt[1 + j] = b.add(cur[1 + j], lv[j]);
  for (int j = 0; j < n; ++j) nxt[1 + n + j] = b.add(cur[1 + n + j], ds_out[j]);
}

// Plain lp_d path (no sums updated, returns 0).
void emit_bern_plain_path(mj::Builder& b, int lanes, bool use_fma,
                          mj::Block plain_vhdr, mj::Value yt, mj::Value sign,
                          mj::Value lp, mj::Value d, mj::Value m,
                          const BernTags& tags) {
  const mj::Block plain_vbody = b.block();
  const mj::Block plain_thdr = b.block({mj::Type::I64});
  b.set_block(plain_vhdr);
  const mj::Value pi = b.param(plain_vhdr, 0);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(pi, b.ci64(lanes)), m), plain_vbody, {},
            plain_thdr, {pi});
  b.set_block(plain_vbody);
  const mj::Value poff = b.shl(pi, b.ci64(3));
  mj::Value plp, pdv;
  emit_bern_lp_d_step(b, use_fma, yt, sign, lp, d, poff, 0, tags, plp, pdv);
  b.br(plain_vhdr, {b.add(pi, b.ci64(lanes))});
  emit_bern_scalar_lp_d_loop(b, use_fma, plain_thdr, yt, sign, lp, d, m, tags,
                             0);
}

mj::Block emit_bern_prologue(mj::Builder& b, const mj::Target& target,
                             bool use_fma, mj::Value yt, mj::Value sign,
                             mj::Value lp, mj::Value d, mj::Value m,
                             mj::Value do_sums, const BernTags& tags) {
  const int lanes = target.f64_lanes();
  const mj::Value any_out =
      emit_bern_exp_pass(b, lanes, use_fma, yt, d, m, tags.yt, tags.d,
                         target.avx2 || target.isa == mj::Isa::A64);
  const mj::Value can_sum = b.band(b.cmp(mj::Cond::Ne, do_sums, b.ci32(0)),
                                   b.cmp(mj::Cond::Eq, any_out, b.ci32(0)));
  const mj::Block sum_entry = b.block();
  const mj::Block plain_vhdr = b.block({mj::Type::I64});
  b.br_cond(can_sum, sum_entry, {}, plain_vhdr, {b.ci64(0)});
  emit_bern_plain_path(b, lanes, use_fma, plain_vhdr, yt, sign, lp, d, m, tags);
  return sum_entry;
}

// --- 5. bernoulli_logit_block (two-loop exp_pass + lp_d + fused sums) ------

bool build_bernoulli_block(const mj::Target& target, int n_cols, mj::Code& code,
                           std::string* err) {
  const int lanes = target.f64_lanes();
  if (lanes != 2 && lanes != 4) {
    if (err) *err = "bernoulli_logit_block requires 2 or 4 f64 lanes";
    return false;
  }
  const bool use_fma = target.has_fma;

  mj::Function fn;
  const mj::Sig sig =
      make_i64_sig(mj::Type::I32, 10, 0b1110101111, 6, mj::Type::I32);
  mj::Builder b(fn, lanes, sig);

  const mj::Value yt = b.arg(0);
  const mj::Value sign = b.arg(1);
  const mj::Value lp = b.arg(2);
  const mj::Value d = b.arg(3);
  const mj::Value m = b.arg(4);
  const mj::Value x_cols = b.arg(5);
  const mj::Value do_sums = b.arg(6);
  const mj::Value lps4 = b.arg(7);
  const mj::Value ds4 = b.arg(8);
  const mj::Value cols_p = b.arg(9);

  const BernTags tags;

  // Load x column pointers once.
  mj::Value x_ptr[8];
  for (int c = 0; c < n_cols; ++c)
    x_ptr[c] = b.load(mj::Type::I64, x_cols, c * 8, tags.x);

  const mj::Block sum_entry =
      emit_bern_prologue(b, target, use_fma, yt, sign, lp, d, m, do_sums, tags);

  // Fused lp_d + Redux4 + Pair2 sums path (all rows in [-20, 20], returns 1)
  const int n_redux_vecs = (lanes == 4) ? 2 : 4;  // lps + ds
  std::vector<mj::Type> sum_params;
  sum_params.push_back(mj::Type::I64);  // i
  for (int r = 0; r < n_redux_vecs; ++r) sum_params.push_back(mj::Type::F64V);
  // Hold one F64V accumulator per column (4 lanes on AVX2, 2 lanes on NEON)
  // so Pair2 runs a single vector load + FMA per column inside sum_body.
  // On AVX2, also maintain ONE shared F64V sum of |x| across all columns
  // (since |d[i]| <= 1, sum_i |x_{c,i}*d_i| <= sum_{c,i} |x_{c,i}|). At
  // sum_store, check both finiteness and the sound Higham worst-case error
  // bound: 4*m*u * (sum|x| + sum|init|) <= 1e-9 * |even + odd|, u = 2^-53. If
  // any column fails (overflow, NaN, or within-/cross-lane cancellation), a
  // cold path recomputes all columns in sequential Pair2 order from finalized
  // d[0..m) and the untouched cols_p.
  if (lanes == 4 && n_cols > 0) sum_params.push_back(mj::Type::F64V);  // abs_x
  for (int c = 0; c < n_cols; ++c) sum_params.push_back(mj::Type::F64V);
  const int col_base = (lanes == 4) ? (n_cols > 0 ? 4 : 3) : 5;

  const mj::Block sum_hdr = b.block(sum_params);
  const mj::Block sum_body = b.block();
  const mj::Block sum_pair = b.block(sum_params);
  const mj::Block sum_pair_body = b.block();
  const mj::Block sum_store = b.block(sum_params);
  const mj::Block sum_tail = b.block({mj::Type::I64});

  b.set_block(sum_entry);
  std::vector<mj::Value> init_args;
  init_args.push_back(b.ci64(0));
  load_bern_lps_ds(b, lanes, lps4, ds4, tags.sum, init_args);
  if (lanes == 4) {
    if (n_cols > 0) {
      const mj::Value z0 = b.splat(b.cf64(0.0));
      init_args.push_back(z0);  // shared |x| sum
      for (int c = 0; c < n_cols; ++c) {
        mj::Value acc =
            b.insert(z0, b.load(mj::Type::F64, cols_p, c * 16, tags.sum), 0);
        acc = b.insert(acc, b.load(mj::Type::F64, cols_p, c * 16 + 8, tags.sum),
                       1);
        init_args.push_back(acc);
      }
    }
  } else {
    for (int c = 0; c < n_cols; ++c)
      init_args.push_back(b.load(mj::Type::F64V, cols_p, c * 16, tags.sum));
  }
  b.br(sum_hdr, init_args);

  b.set_block(sum_hdr);
  auto s_cur = block_params(b, sum_hdr, sum_params.size());
  b.br_cond(b.cmp(mj::Cond::Le, b.add(s_cur[0], b.ci64(4)), m), sum_body, {},
            sum_pair, s_cur);

  b.set_block(sum_body);
  std::vector<mj::Value> s_next = s_cur;
  s_next[0] = b.add(s_cur[0], b.ci64(4));
  const mj::Value soff = b.shl(s_cur[0], b.ci64(3));
  mj::Value ds_tmp[2];
  emit_bern_redux4_step(b, lanes, use_fma, yt, sign, lp, d, soff, tags, s_cur,
                        s_next, ds_tmp);
  if (lanes == 4) {
    if (n_cols > 0) {
      mj::Value x_abs = s_cur[3];
      for (int c = 0; c < n_cols; ++c) {
        const mj::Value xv =
            load_at(b, mj::Type::F64V, x_ptr[c], soff, 0, tags.x);
        s_next[col_base + c] =
            emit_madd(b, use_fma, xv, ds_tmp[0], s_cur[col_base + c]);
        x_abs = b.add(x_abs, b.abs(xv));
      }
      s_next[3] = x_abs;
    }
  } else {
    for (int c = 0; c < n_cols; ++c) {
      const mj::Value x0 =
          load_at(b, mj::Type::F64V, x_ptr[c], soff, 0, tags.x);
      const mj::Value x1 =
          load_at(b, mj::Type::F64V, x_ptr[c], soff, 16, tags.x);
      mj::Value vc = emit_madd(b, use_fma, x0, ds_tmp[0], s_cur[5 + c]);
      vc = emit_madd(b, use_fma, x1, ds_tmp[1], vc);
      s_next[5 + c] = vc;
    }
  }
  b.br(sum_hdr, s_next);

  // Optional leftover pair (columns only; Redux4 reads tail from lp/d)
  b.set_block(sum_pair);
  auto sp_cur = block_params(b, sum_pair, sum_params.size());
  b.br_cond(b.cmp(mj::Cond::Le, b.add(sp_cur[0], b.ci64(2)), m), sum_pair_body,
            {}, sum_store, sp_cur);

  b.set_block(sum_pair_body);
  std::vector<mj::Value> sp_next = sp_cur;
  sp_next[0] = b.add(sp_cur[0], b.ci64(2));
  const mj::Value spoff = b.shl(sp_cur[0], b.ci64(3));
  if (lanes == 4) {
    mj::Value ds_pair[2];
    for (int j = 0; j < 2; ++j) {
      const int32_t disp = j * 8;
      mj::Value lv, dv;
      emit_bern_lp_d_vec(
          b, b.splat(load_at(b, mj::Type::F64, yt, spoff, disp, tags.yt)),
          b.splat(load_at(b, mj::Type::F64, d, spoff, disp, tags.d)),
          b.splat(load_at(b, mj::Type::F64, sign, spoff, disp, tags.sg)),
          use_fma, lv, dv);
      const mj::Value ls = b.extract(lv, 0);
      ds_pair[j] = b.extract(dv, 0);
      store_at(b, ls, lp, spoff, disp, tags.lp);
      store_at(b, ds_pair[j], d, spoff, disp, tags.d);
    }
    if (n_cols > 0) {
      mj::Value x_abs = sp_cur[3];
      for (int c = 0; c < n_cols; ++c) {
        const mj::Value xp = b.add(x_ptr[c], spoff);
        const mj::Value x0 = b.load(mj::Type::F64, xp, 0, tags.x);
        const mj::Value x1 = b.load(mj::Type::F64, xp, 8, tags.x);
        mj::Value acc = sp_cur[col_base + c];
        const mj::Value a0 =
            emit_madd(b, use_fma, x0, ds_pair[0], b.extract(acc, 0));
        const mj::Value a1 =
            emit_madd(b, use_fma, x1, ds_pair[1], b.extract(acc, 1));
        acc = b.insert(acc, a0, 0);
        acc = b.insert(acc, a1, 1);
        sp_next[col_base + c] = acc;
        x_abs = b.insert(x_abs, b.add(b.extract(x_abs, 0), b.abs(x0)), 0);
        x_abs = b.insert(x_abs, b.add(b.extract(x_abs, 1), b.abs(x1)), 1);
      }
      sp_next[3] = x_abs;
    }
  } else {
    mj::Value lv, dv;
    emit_bern_lp_d_step(b, use_fma, yt, sign, lp, d, spoff, 0, tags, lv, dv);
    for (int c = 0; c < n_cols; ++c) {
      const mj::Value xv =
          b.load(mj::Type::F64V, b.add(x_ptr[c], spoff), 0, tags.x);
      sp_next[5 + c] = emit_madd(b, use_fma, xv, dv, sp_cur[5 + c]);
    }
  }
  b.br(sum_store, sp_next);

  b.set_block(sum_store);
  const mj::Value sti = b.param(sum_store, 0);
  store_bern_lps_ds(b, lanes, sum_store, lps4, ds4, tags.sum);
  if (lanes == 4) {
    if (n_cols > 0) {
      const mj::Block sum_store_ok = b.block();
      const mj::Block sum_recompute = b.block();
      b.set_cold(sum_recompute);
      const mj::Value fmax = b.cf64(1.7976931348623157e+308);
      const mj::Value four_u = b.cf64(0x1.0p-51);
      const mj::Value tol_rel = b.cf64(1e-9);
      mj::Value s_abs = b.hadd(b.param(sum_store, 3));
      for (int c = 0; c < n_cols; ++c) {
        s_abs = b.add(s_abs,
                      b.abs(b.load(mj::Type::F64, cols_p, c * 16, tags.sum)));
        s_abs = b.add(
            s_abs, b.abs(b.load(mj::Type::F64, cols_p, c * 16 + 8, tags.sum)));
      }
      const mj::Value err_bound = b.mul(b.mul(b.i64_to_f64(m), four_u), s_abs);
      mj::Value all_ok = b.cmp(mj::Cond::Le, b.abs(s_abs), fmax);
      all_ok = b.band(all_ok, b.cmp(mj::Cond::Le, b.abs(err_bound), fmax));
      auto le_ok = [&](mj::Value a, mj::Value bv) {
        all_ok = b.band(all_ok, b.cmp(mj::Cond::Le, a, bv));
      };
      mj::Value evens[8];
      mj::Value odds[8];
      for (int c = 0; c < n_cols; ++c) {
        const mj::Value acc = b.param(sum_store, col_base + c);
        const mj::Value e = b.add(b.extract(acc, 0), b.extract(acc, 2));
        const mj::Value o = b.add(b.extract(acc, 1), b.extract(acc, 3));
        const mj::Value acomb = b.abs(b.add(e, o));
        evens[c] = e;
        odds[c] = o;
        le_ok(b.abs(e), fmax);
        le_ok(b.abs(o), fmax);
        le_ok(acomb, fmax);
        le_ok(err_bound, b.mul(tol_rel, acomb));
      }
      b.br_cond(all_ok, sum_store_ok, {}, sum_recompute, {});

      b.set_block(sum_store_ok);
      for (int c = 0; c < n_cols; ++c) {
        b.store(evens[c], cols_p, c * 16, tags.sum);
        b.store(odds[c], cols_p, c * 16 + 8, tags.sum);
      }
      b.br(sum_tail, {sti});

      b.set_block(sum_recompute);
      const mj::Value pair_end = b.band(m, b.ci64(-2));
      const mj::Block rc_chdr = b.block({mj::Type::I64});
      const mj::Block rc_cbody = b.block();
      const mj::Block rc_ihdr =
          b.block({mj::Type::I64, mj::Type::F64, mj::Type::F64});
      const mj::Block rc_ibody = b.block();
      const mj::Block rc_cstore = b.block({mj::Type::F64, mj::Type::F64});
      b.br(rc_chdr, {b.ci64(0)});

      b.set_block(rc_chdr);
      const mj::Value rc_c = b.param(rc_chdr, 0);
      b.br_cond(b.cmp(mj::Cond::Lt, rc_c, b.ci64(n_cols)), rc_cbody, {},
                sum_tail, {sti});

      b.set_block(rc_cbody);
      const mj::Value rc_coff = b.shl(rc_c, b.ci64(4));
      const mj::Value rc_xp =
          b.load_idx(mj::Type::I64, x_cols, rc_c, 3, tags.x);
      const mj::Value rc_a0 =
          load_at(b, mj::Type::F64, cols_p, rc_coff, 0, tags.sum);
      const mj::Value rc_a1 =
          load_at(b, mj::Type::F64, cols_p, rc_coff, 8, tags.sum);
      b.br(rc_ihdr, {b.ci64(0), rc_a0, rc_a1});

      b.set_block(rc_ihdr);
      const mj::Value rc_i = b.param(rc_ihdr, 0);
      const mj::Value cur0 = b.param(rc_ihdr, 1);
      const mj::Value cur1 = b.param(rc_ihdr, 2);
      b.br_cond(b.cmp(mj::Cond::Lt, rc_i, pair_end), rc_ibody, {}, rc_cstore,
                {cur0, cur1});

      b.set_block(rc_ibody);
      const mj::Value roff = b.shl(rc_i, b.ci64(3));
      const mj::Value nx0 = emit_madd(
          b, use_fma, load_at(b, mj::Type::F64, rc_xp, roff, 0, tags.x),
          load_at(b, mj::Type::F64, d, roff, 0, tags.d), cur0);
      const mj::Value nx1 = emit_madd(
          b, use_fma, load_at(b, mj::Type::F64, rc_xp, roff, 8, tags.x),
          load_at(b, mj::Type::F64, d, roff, 8, tags.d), cur1);
      b.br(rc_ihdr, {b.add(rc_i, b.ci64(2)), nx0, nx1});

      b.set_block(rc_cstore);
      store_at(b, b.param(rc_cstore, 0), cols_p, rc_coff, 0, tags.sum);
      store_at(b, b.param(rc_cstore, 1), cols_p, rc_coff, 8, tags.sum);
      b.br(rc_chdr, {b.add(rc_c, b.ci64(1))});
    } else {
      b.br(sum_tail, {sti});
    }
  } else {
    for (int c = 0; c < n_cols; ++c)
      b.store(b.param(sum_store, 5 + c), cols_p, c * 16, tags.sum);
    b.br(sum_tail, {sti});
  }

  emit_bern_scalar_lp_d_loop(b, use_fma, sum_tail, yt, sign, lp, d, m, tags, 1);
  return mj::compile(fn, target, code, err);
}

// --- 6. bernoulli_logit_block_k1 (K=1 with fused Redux4 + Inner8) ----------

bool build_bernoulli_k1(const mj::Target& target, mj::Code& code,
                        std::string* err) {
  const int lanes = target.f64_lanes();
  if (lanes != 2 && lanes != 4) {
    if (err) *err = "bernoulli_logit_block_k1 requires 2 or 4 f64 lanes";
    return false;
  }
  const bool use_fma = target.has_fma;

  mj::Function fn;
  const mj::Sig sig =
      make_i64_sig(mj::Type::I32, 11, 0b11100101111, 7, mj::Type::I32);
  mj::Builder b(fn, lanes, sig);

  const mj::Value yt = b.arg(0);
  const mj::Value sign = b.arg(1);
  const mj::Value lp = b.arg(2);
  const mj::Value d = b.arg(3);
  const mj::Value m = b.arg(4);
  const mj::Value x0 = b.arg(5);
  const mj::Value inner8_end = b.arg(6);
  const mj::Value do_sums = b.arg(7);
  const mj::Value lps4 = b.arg(8);
  const mj::Value ds4 = b.arg(9);
  const mj::Value p8 = b.arg(10);

  const BernTags tags;

  const mj::Block sum_entry =
      emit_bern_prologue(b, target, use_fma, yt, sign, lp, d, m, do_sums, tags);

  // Fused lp_d + Redux4 + Inner8 path (8 rows per iteration up to inner8_end)
  const int n_acc = (lanes == 4) ? 4 : 8;  // lps, ds, p8
  std::vector<mj::Type> s_types;
  s_types.push_back(mj::Type::I64);
  for (int i = 0; i < n_acc; ++i) s_types.push_back(mj::Type::F64V);

  const mj::Block s8_hdr = b.block(s_types);
  const mj::Block s8_body = b.block();
  const mj::Block s4_hdr = b.block(s_types);
  const mj::Block s4_body = b.block();
  const mj::Block s_store = b.block(s_types);
  const mj::Block s_tail = b.block({mj::Type::I64});

  b.set_block(sum_entry);
  std::vector<mj::Value> init;
  init.push_back(b.ci64(0));
  load_bern_lps_ds(b, lanes, lps4, ds4, tags.sum, init);
  if (lanes == 4) {
    init.push_back(b.load(mj::Type::F64V, p8, 0, tags.sum));
    init.push_back(b.load(mj::Type::F64V, p8, 32, tags.sum));
  } else {
    for (int q = 0; q < 4; ++q)
      init.push_back(b.load(mj::Type::F64V, p8, q * 16, tags.sum));
  }
  b.br(s8_hdr, init);

  b.set_block(s8_hdr);
  auto cur = block_params(b, s8_hdr, s_types.size());
  b.br_cond(b.cmp(mj::Cond::Le, b.add(cur[0], b.ci64(8)), inner8_end), s8_body,
            {}, s4_hdr, cur);

  b.set_block(s8_body);
  std::vector<mj::Value> nxt = cur;
  nxt[0] = b.add(cur[0], b.ci64(8));
  const mj::Value off8 = b.shl(cur[0], b.ci64(3));
  if (lanes == 4) {
    mj::Value l0, d0, l1, d1;
    emit_bern_lp_d_step(b, use_fma, yt, sign, lp, d, off8, 0, tags, l0, d0);
    emit_bern_lp_d_step(b, use_fma, yt, sign, lp, d, off8, 32, tags, l1, d1);
    nxt[1] = b.add(b.add(cur[1], l0), l1);
    nxt[2] = b.add(b.add(cur[2], d0), d1);
    nxt[3] =
        emit_madd(b, use_fma, load_at(b, mj::Type::F64V, x0, off8, 0, tags.x),
                  d0, cur[3]);
    nxt[4] =
        emit_madd(b, use_fma, load_at(b, mj::Type::F64V, x0, off8, 32, tags.x),
                  d1, cur[4]);
  } else {
    mj::Value lv[4], dv[4];
    for (int q = 0; q < 4; ++q) {
      const int32_t disp = q * 16;
      emit_bern_lp_d_step(b, use_fma, yt, sign, lp, d, off8, disp, tags, lv[q],
                          dv[q]);
      nxt[5 + q] = emit_madd(b, use_fma,
                             load_at(b, mj::Type::F64V, x0, off8, disp, tags.x),
                             dv[q], cur[5 + q]);
    }
    nxt[1] = b.add(b.add(cur[1], lv[0]), lv[2]);
    nxt[2] = b.add(b.add(cur[2], lv[1]), lv[3]);
    nxt[3] = b.add(b.add(cur[3], dv[0]), dv[2]);
    nxt[4] = b.add(b.add(cur[4], dv[1]), dv[3]);
  }
  b.br(s8_hdr, nxt);

  // Remaining full groups of 4 rows (Redux4 only, NOT Inner8)
  b.set_block(s4_hdr);
  auto c4 = block_params(b, s4_hdr, s_types.size());
  b.br_cond(b.cmp(mj::Cond::Le, b.add(c4[0], b.ci64(4)), m), s4_body, {},
            s_store, c4);

  b.set_block(s4_body);
  std::vector<mj::Value> n4 = c4;
  n4[0] = b.add(c4[0], b.ci64(4));
  const mj::Value off4 = b.shl(c4[0], b.ci64(3));
  mj::Value ds_tmp[2];
  emit_bern_redux4_step(b, lanes, use_fma, yt, sign, lp, d, off4, tags, c4, n4,
                        ds_tmp);
  b.br(s4_hdr, n4);

  b.set_block(s_store);
  const mj::Value sti = b.param(s_store, 0);
  store_bern_lps_ds(b, lanes, s_store, lps4, ds4, tags.sum);
  if (lanes == 4) {
    b.store(b.param(s_store, 3), p8, 0, tags.sum);
    b.store(b.param(s_store, 4), p8, 32, tags.sum);
  } else {
    for (int q = 0; q < 4; ++q)
      b.store(b.param(s_store, 5 + q), p8, q * 16, tags.sum);
  }
  b.br(s_tail, {sti});

  emit_bern_scalar_lp_d_loop(b, use_fma, s_tail, yt, sign, lp, d, m, tags, 1);
  return mj::compile(fn, target, code, err);
}

// --- 7. poisson_log_block (2x unrolled, branchless vector loop) ------------

bool build_poisson_block(const mj::Target& target, mj::Code& code,
                         std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = kBlockMathHasFma && target.has_fma;

  mj::Function fn;
  const mj::Sig sig = make_i64_sig(mj::Type::Void, 7, 0b1011111);
  mj::Builder b(fn, lanes, sig);

  const mj::Value eta = b.arg(0);
  const mj::Value al = b.arg(1);
  const mj::Value y = b.arg(2);
  const mj::Value lp = b.arg(3);
  const mj::Value d = b.arg(4);
  const mj::Value m = b.arg(5);
  const mj::Value tab = b.arg(6);

  const mj::MemTag tag_eta{1, true}, tag_al{2, true}, tag_y{3, true}, tag_lp{4},
      tag_d{5}, tag_tab{6, true, true};

  const mj::Value c700 = b.splat(b.cf64(700.0));
  const mj::Value zero_v = b.splat(b.cf64(0.0));

  auto emit_step = [&](mj::Value off8, mj::Value off4, int32_t disp8,
                       int32_t disp4) -> mj::Value {
    const mj::Value theta =
        b.add(load_at(b, mj::Type::F64V, eta, off8, disp8, tag_eta),
              load_at(b, mj::Type::F64V, al, off8, disp8, tag_al));
    const mj::Value in = b.cmp(mj::Cond::Le, b.abs(theta), c700);
    const mj::Value th_safe = b.vselect(in, theta, zero_v);
    const mj::Value ev =
        emit_exp_tab(b, target, th_safe, tab, tag_tab, use_fma);
    mj::Value yv = b.splat(b.cf64(0.0));
    for (int l = 0; l < lanes; ++l) {
      const mj::Value ys = b.i32_to_f64(
          load_at(b, mj::Type::I32, y, off4, disp4 + l * 4, tag_y));
      yv = (l == 0) ? b.splat(ys) : b.insert(yv, ys, l);
    }
    store_at(b, b.sub(b.mul(yv, theta), ev), lp, off8, disp8, tag_lp);
    store_at(b, b.sub(yv, ev), d, off8, disp8, tag_d);
    return in;
  };

  const auto [i, out1] = emit_unrolled2_in_range(
      b, lanes, m,
      [&](mj::Value i2) {
        const mj::Value off8_2 = b.shl(i2, b.ci64(3));
        const mj::Value off4_2 = b.shl(i2, b.ci64(2));
        const mj::Value in0 = emit_step(off8_2, off4_2, 0, 0);
        const mj::Value in1 = emit_step(off8_2, off4_2, lanes * 8, lanes * 4);
        return b.band(in0, in1);
      },
      [&](mj::Value i1) {
        return emit_step(b.shl(i1, b.ci64(3)), b.shl(i1, b.ci64(2)), 0, 0);
      });

  const mj::Block fix_call = b.block();
  const mj::Block thdr = b.block({mj::Type::I64});
  const mj::Block done = b.block();
  b.set_cold(fix_call);
  b.br_cond(b.any(out1), fix_call, {}, thdr, {i});

  b.set_block(fix_call);
  b.call(reinterpret_cast<const void*>(&helper_poisson_fixup),
         mj::sig_of(&helper_poisson_fixup), {eta, al, y, lp, d, i}, false);
  b.br(thdr, {i});

  emit_range_loop(b, thdr, m, done, [&](mj::Value ti) {
    const mj::Value ths = b.add(b.load_idx(mj::Type::F64, eta, ti, 3, tag_eta),
                                b.load_idx(mj::Type::F64, al, ti, 3, tag_al));
    const mj::Value es =
        b.call(reinterpret_cast<const void*>(&helper_poisson_exp),
               mj::sig_of(&helper_poisson_exp), {ths}, true);
    const mj::Value yds =
        b.i32_to_f64(b.load_idx(mj::Type::I32, y, ti, 2, tag_y));
    b.store_idx(b.sub(b.mul(yds, ths), es), lp, ti, 3, tag_lp);
    b.store_idx(b.sub(yds, es), d, ti, 3, tag_d);
  });

  b.set_block(done);
  b.ret();
  return mj::compile(fn, target, code, err);
}

// --- 8. normal_id_block (scalar sigma, exact bit-for-bit) ------------------

bool build_normal_block(const mj::Target& target, mj::Code& code,
                        std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig =
      make_i64_sig(mj::Type::Void, 7, 0b0110111, 3, mj::Type::F64);
  mj::Builder b(fn, lanes, sig);

  const mj::Value y = b.arg(0);
  const mj::Value eta = b.arg(1);
  const mj::Value al = b.arg(2);
  const mj::Value inv_s = b.arg(3);
  const mj::Value lp = b.arg(4);
  const mj::Value d = b.arg(5);
  const mj::Value m = b.arg(6);

  const mj::MemTag tag_y{1, true}, tag_eta{2, true}, tag_al{3, true}, tag_lp{4},
      tag_d{5};

  const mj::Value inv_sv = b.splat(inv_s);

  const mj::Block vhdr = b.block({mj::Type::I64});
  const mj::Block vbody = b.block();
  const mj::Block thdr = b.block({mj::Type::I64});
  const mj::Block done = b.block();

  b.br(vhdr, {b.ci64(0)});

  b.set_block(vhdr);
  const mj::Value i = b.param(vhdr, 0);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i, b.ci64(lanes)), m), vbody, {}, thdr,
            {i});

  b.set_block(vbody);
  const mj::Value off = b.shl(i, b.ci64(3));
  const mj::Value yv = load_at(b, mj::Type::F64V, y, off, 0, tag_y);
  const mj::Value ev = load_at(b, mj::Type::F64V, eta, off, 0, tag_eta);
  const mj::Value av = load_at(b, mj::Type::F64V, al, off, 0, tag_al);
  const mj::Value ys = b.mul(b.sub(b.sub(yv, ev), av), inv_sv);
  store_at(b, b.mul(ys, ys), lp, off, 0, tag_lp);
  store_at(b, b.mul(inv_sv, ys), d, off, 0, tag_d);
  b.br(vhdr, {b.add(i, b.ci64(lanes))});

  emit_range_loop(b, thdr, m, done, [&](mj::Value ti) {
    const mj::Value yst =
        b.mul(b.sub(b.sub(b.load_idx(mj::Type::F64, y, ti, 3, tag_y),
                          b.load_idx(mj::Type::F64, eta, ti, 3, tag_eta)),
                    b.load_idx(mj::Type::F64, al, ti, 3, tag_al)),
              inv_s);
    b.store_idx(b.mul(yst, yst), lp, ti, 3, tag_lp);
    b.store_idx(b.mul(inv_s, yst), d, ti, 3, tag_d);
  });

  b.set_block(done);
  b.ret();
  return mj::compile(fn, target, code, err);
}

// --- Fork-safe single-compilation atomic cache -----------------------------

bool host_target_ok(uint64_t epoch, mj::Target& target) noexcept {
  if (jit_disabled_by_env(epoch)) return false;
  target = mj::Target::host();
  return mj::host_can_run(target) && mj::install_supported();
}

const CacheEntry* get_cache() noexcept {
  return g_cache.get_or_init([](uint64_t epoch, CacheEntry& entry) -> bool {
    mj::Target target;
    if (!host_target_ok(epoch, target)) return false;

    // Cap Bernoulli Redux4/Pair2/Inner8 builders to 4 lanes on AVX-512 hosts
    // (those builders specialize for 2-lane NEON/SSE and 4-lane AVX2).
    const mj::Target bern_target =
        target.avx512 ? mj::Target::x64_avx2(target.abi) : target;

    mj::Code codes[13];
    std::string err;
    if (!build_glm_eta(target, codes[0], &err) ||
        !build_bernoulli_k1(bern_target, codes[1], &err) ||
        !build_poisson_block(target, codes[2], &err) ||
        !build_normal_block(target, codes[3], &err)) {
      return false;
    }
    for (int nc = 0; nc <= 8; ++nc) {
      if (!build_bernoulli_block(bern_target, nc, codes[4 + nc], &err))
        return false;
    }
    if (!entry.slab.install(codes, 13, &err)) return false;

    entry.glm_eta = entry.slab.entry_as<GlmEtaFn>(0);
    entry.bern_k1 = entry.slab.entry_as<BernoulliK1Fn>(1);
    entry.pois = entry.slab.entry_as<PoissonBlockFn>(2);
    entry.norm = entry.slab.entry_as<NormalBlockFn>(3);
    for (int nc = 0; nc <= 8; ++nc)
      entry.bern[nc] = entry.slab.entry_as<BernoulliBlockFn>(4 + nc);
    entry.info.available = true;
    entry.info.lanes = target.f64_lanes();
    entry.info.has_fma = target.has_fma;
    entry.info.target_name = target.name();
    return true;
  });
}

const LseKEntry* get_lse_k(int K) noexcept {
  if (K < 2 || K > 8) return nullptr;
  return g_lse_k[K].get_or_init([K](uint64_t epoch, LseKEntry& entry) -> bool {
    mj::Target target;
    if (!host_target_ok(epoch, target)) return false;

    mj::Code codes[2];
    std::string err;
    if (!build_short_lse_rows(target, K, codes[0], &err) ||
        !build_short_lse_pullback(target, K, codes[1], &err)) {
      return false;
    }

    if (!entry.slab.install(codes, 2, &err)) return false;
    entry.fwd = entry.slab.entry_as<ShortLseRowsFn>(0);
    entry.bwd = entry.slab.entry_as<ShortLsePullbackFn>(1);
    return true;
  });
}

#endif  // STANLI_JIT_FUSED_BACKEND

}  // namespace

#ifdef STANLI_JIT_FUSED_BACKEND

bool backend_compiled() noexcept { return true; }
bool active() noexcept { return get_cache() != nullptr; }

Info info() noexcept {
  const CacheEntry* c = get_cache();
  return c != nullptr ? c->info : Info{};
}

bool short_lse_rows(const double* x, int64_t rs, int64_t K, int64_t R,
                    double* out) noexcept {
  if (R <= 0) return true;
  if (K < 2 || K > 8) return false;
  const LseKEntry* e = get_lse_k(static_cast<int>(K));
  if (!e) return false;
  mj::call_entry(e->fwd, x, rs * 8, R, out, block_math::kExpTab);
  return true;
}

bool short_lse_rows_pullback(const double* x, int64_t rs, int64_t K, int64_t R,
                             const double* y, const double* t,
                             double* c) noexcept {
  if (R <= 0) return true;
  if (K < 2 || K > 8) return false;
  const LseKEntry* e = get_lse_k(static_cast<int>(K));
  if (!e) return false;
  mj::call_entry(e->bwd, x, rs * 8, R, y, t, c, block_math::kExpTab);
  return true;
}

bool glm_block_eta(const double* X_col, int64_t ldX, int64_t K, int64_t m,
                   const double* beta, double* eta) noexcept {
  if (m <= 0 || K <= 0) return true;
  const CacheEntry* c = get_cache();
  if (!c) return false;
  mj::call_entry(c->glm_eta, X_col, ldX * 8, K, m, beta, eta);
  return true;
}

template <class F>
bool run_bern(int64_t m, int do_sums, int* did_sums, F&& call) noexcept {
  if (m <= 0) {
    if (did_sums) *did_sums = do_sums ? 1 : 0;
    return true;
  }
  const CacheEntry* c = get_cache();
  if (!c) return false;
  const int ds = call(*c);
  if (did_sums) *did_sums = ds;
  return true;
}

bool bernoulli_logit_block(const double* yt, const double* sign, double* lp,
                           double* d, int64_t m, const double* const* x_cols,
                           int64_t n_cols, int do_sums, double* lps4,
                           double* ds4, double* cols_pair2,
                           int* did_sums) noexcept {
  if (n_cols < 0 || n_cols > 8) return false;
  return run_bern(m, do_sums, did_sums, [&](const CacheEntry& c) {
    return mj::call_entry(c.bern[n_cols], yt, sign, lp, d, m, x_cols, do_sums,
                          lps4, ds4, cols_pair2);
  });
}

bool bernoulli_logit_block_k1(const double* yt, const double* sign, double* lp,
                              double* d, int64_t m, const double* x0,
                              int64_t inner8_end, int do_sums, double* lps4,
                              double* ds4, double* p8, int* did_sums) noexcept {
  return run_bern(m, do_sums, did_sums, [&](const CacheEntry& c) {
    return mj::call_entry(c.bern_k1, yt, sign, lp, d, m, x0, inner8_end,
                          do_sums, lps4, ds4, p8);
  });
}

bool poisson_log_block(const double* eta, const double* al, const int32_t* y,
                       double* lp, double* d, int64_t m) noexcept {
  if (m <= 0) return true;
  const CacheEntry* c = get_cache();
  if (!c) return false;
  mj::call_entry(c->pois, eta, al, y, lp, d, m, block_math::kExpTab);
  return true;
}

bool normal_id_block(const double* y, const double* eta, const double* al,
                     double inv_sigma, double* lp, double* d,
                     int64_t m) noexcept {
  if (m <= 0) return true;
  const CacheEntry* c = get_cache();
  if (!c) return false;
  mj::call_entry(c->norm, y, eta, al, inv_sigma, lp, d, m);
  return true;
}

#else

bool backend_compiled() noexcept { return false; }
bool active() noexcept { return false; }
Info info() noexcept { return Info{}; }
bool short_lse_rows(const double*, int64_t, int64_t, int64_t,
                    double*) noexcept {
  return false;
}
bool short_lse_rows_pullback(const double*, int64_t, int64_t, int64_t,
                             const double*, const double*, double*) noexcept {
  return false;
}
bool glm_block_eta(const double*, int64_t, int64_t, int64_t, const double*,
                   double*) noexcept {
  return false;
}
bool bernoulli_logit_block(const double*, const double*, double*, double*,
                           int64_t, const double* const*, int64_t, int, double*,
                           double*, double*, int*) noexcept {
  return false;
}
bool bernoulli_logit_block_k1(const double*, const double*, double*, double*,
                              int64_t, const double*, int64_t, int, double*,
                              double*, double*, int*) noexcept {
  return false;
}
bool poisson_log_block(const double*, const double*, const int32_t*, double*,
                       double*, int64_t) noexcept {
  return false;
}
bool normal_id_block(const double*, const double*, const double*, double,
                     double*, double*, int64_t) noexcept {
  return false;
}

#endif  // STANLI_JIT_FUSED_BACKEND

}  // namespace jit_fused
}  // namespace stanli
