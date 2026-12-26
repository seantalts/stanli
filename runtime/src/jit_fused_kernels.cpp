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
double helper_exp(double x) noexcept { return std::exp(x); }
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
double helper_log1p(double x) noexcept { return std::log1p(x); }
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
  const mj::Value all_ones = b.bitcast(b.splat(b.ci64(-1)), mj::Type::MV);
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

// Load a vector of element k across `lanes` rows starting at base with byte
// row stride rs_bytes.
mj::Value load_strided_col(mj::Builder& b, int lanes, mj::Value base,
                           mj::Value rs_bytes, int k, mj::MemTag tag) {
  return mj::loop::load_strided_col(b, lanes, base, rs_bytes, k, tag);
}

void store_strided_col(mj::Builder& b, int lanes, mj::Value v, mj::Value base,
                       mj::Value rs_bytes, int k, mj::MemTag tag) {
  mj::loop::store_strided_col(b, lanes, v, base, rs_bytes, k, tag);
}

// --- 1. short_lse_rows (two-phase tile, K in 2..8) -------------------------

bool build_short_lse_rows(const mj::Target& target, int K, mj::Code& code,
                          std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = kBlockMathHasFma && target.has_fma;
  constexpr int64_t kTile = 64;

  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64},
                    0b11001};
  mj::Builder b(fn, lanes, sig);

  const mj::Value x_base = b.arg(0);
  const mj::Value rs_bytes = b.arg(1);
  const mj::Value R = b.arg(2);
  const mj::Value out_base = b.arg(3);
  const mj::Value tab = b.arg(4);

  const mj::MemTag tag_x{1, true, false};
  const mj::MemTag tag_out{2, false, false};
  const mj::MemTag tag_tab{3, true, true};
  const mj::MemTag tag_m{4, false, false};
  const mj::MemTag tag_s{5, false, false};

  const mj::Value m_buf = b.alloca_(static_cast<uint32_t>(kTile * 8), 16);
  const mj::Value s_buf = b.alloca_(static_cast<uint32_t>(kTile * 8), 16);

  const mj::Value step_bytes = b.mul(rs_bytes, b.ci64(lanes));
  const mj::Value inf_v =
      b.splat(b.cf64(std::numeric_limits<double>::infinity()));
  const mj::Value neg_one_v = b.splat(b.cf64(-1.0));
  const mj::Value zero_v = b.splat(b.cf64(0.0));
  const mj::Value all_ones_mv = b.bitcast(b.splat(b.ci64(-1)), mj::Type::MV);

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

  mj::Value any_sp = b.bitcast(b.splat(b.ci64(0)), mj::Type::MV);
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
  const mj::Value lr = K == 2
                           ? b.call(reinterpret_cast<const void*>(kLibmLog1p),
                                    mj::sig_of(&helper_log1p), {sr}, true)
                           : b.call(reinterpret_cast<const void*>(kLibmLog),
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
  (void)zero_v;
  return mj::compile(fn, target, code, err);
}

// --- 3. short_lse_rows_pullback (single fused loop, K in 2..8) -------------

bool build_short_lse_pullback(const mj::Target& target, int K, mj::Code& code,
                              std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = kBlockMathHasFma && target.has_fma;

  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I64},
                    0b1111001};
  mj::Builder b(fn, lanes, sig);

  const mj::Value x_base = b.arg(0);
  const mj::Value rs_bytes = b.arg(1);
  const mj::Value R = b.arg(2);
  const mj::Value y_base = b.arg(3);
  const mj::Value t_base = b.arg(4);
  const mj::Value c_base = b.arg(5);
  const mj::Value tab = b.arg(6);

  const mj::MemTag tag_x{1, true, false};
  const mj::MemTag tag_y{2, true, false};
  const mj::MemTag tag_t{3, true, false};
  const mj::MemTag tag_c{4, false, false};
  const mj::MemTag tag_tab{5, true, true};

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
  const mj::Value r = b.param(vhdr, 0);
  const mj::Value xp = b.param(vhdr, 1);
  const mj::Value yp = b.param(vhdr, 2);
  const mj::Value tp = b.param(vhdr, 3);
  const mj::Value cp = b.param(vhdr, 4);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(r, b.ci64(lanes)), R), vbody, {}, tail,
            {r, xp, yp, tp, cp});

  b.set_block(vbody);
  const mj::Value yv = b.load(mj::Type::F64V, yp, 0, tag_y);
  const mj::Value tv = b.load(mj::Type::F64V, tp, 0, tag_t);
  std::vector<mj::Value> ev(static_cast<size_t>(K));
  mj::Value any_sp = b.bitcast(b.splat(b.ci64(0)), mj::Type::MV);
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
  b.br(vhdr, {b.add(r, b.ci64(lanes)), b.add(xp, step_bytes),
              b.add(yp, step_vec_bytes), b.add(tp, step_vec_bytes),
              b.add(cp, step_bytes)});

  b.set_block(vstore);
  for (int k = 0; k < K; ++k) {
    const mj::Value ek = b.param(vstore, k);
    const mj::Value cv = load_strided_col(b, lanes, cp, rs_bytes, k, tag_c);
    // Exact non-FMA form matching short_lse.hpp:95 (-ffp-contract=off).
    const mj::Value cv_new = b.add(cv, b.mul(tv, ek));
    store_strided_col(b, lanes, cv_new, cp, rs_bytes, k, tag_c);
  }
  b.br(vhdr, {b.add(r, b.ci64(lanes)), b.add(xp, step_bytes),
              b.add(yp, step_vec_bytes), b.add(tp, step_vec_bytes),
              b.add(cp, step_bytes)});

  b.set_block(tail);
  const mj::Value tr = b.param(tail, 0);
  const mj::Value txp = b.param(tail, 1);
  const mj::Value typ = b.param(tail, 2);
  const mj::Value ttp = b.param(tail, 3);
  const mj::Value tcp = b.param(tail, 4);
  const mj::Value trem = b.sub(R, tr);
  const mj::Block tail_call = b.block();
  b.br_cond(b.cmp(mj::Cond::Gt, trem, b.ci64(0)), tail_call, {}, done, {});

  b.set_block(tail_call);
  const mj::Value rs_elems = b.ashr(rs_bytes, b.ci64(3));
  b.call(reinterpret_cast<const void*>(&helper_short_lse_pullback_rows),
         mj::sig_of(&helper_short_lse_pullback_rows),
         {txp, rs_elems, b.ci64(K), trem, typ, ttp, tcp}, false);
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
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64},
                    0b110001};
  mj::Builder b(fn, lanes, sig);

  const mj::Value X = b.arg(0);
  const mj::Value ldX_bytes = b.arg(1);
  const mj::Value K = b.arg(2);
  const mj::Value m = b.arg(3);
  const mj::Value beta = b.arg(4);
  const mj::Value eta = b.arg(5);

  const mj::MemTag tag_x{1, true, false};
  const mj::MemTag tag_b{2, true, false};
  const mj::MemTag tag_e{3, false, false};

  const mj::Block k0_hdr = b.block({mj::Type::I64});
  const mj::Block k0_body = b.block();
  const mj::Block s4_hdr = b.block({mj::Type::I64});
  const mj::Block s4_body = b.block();
  const mj::Block s4_init0 = b.block();
  const mj::Block s4_load = b.block();
  const mj::Block s4_khdr =
      b.block({mj::Type::I64, mj::Type::I64, mj::Type::F64V, mj::Type::F64V,
               mj::Type::F64V, mj::Type::F64V});
  const mj::Block s4_kbody = b.block();
  const mj::Block s4_store =
      b.block({mj::Type::F64V, mj::Type::F64V, mj::Type::F64V, mj::Type::F64V});

  const mj::Block s1_hdr = b.block({mj::Type::I64});
  const mj::Block s1_body = b.block();
  const mj::Block s1_init0 = b.block();
  const mj::Block s1_load = b.block();
  const mj::Block s1_khdr =
      b.block({mj::Type::I64, mj::Type::I64, mj::Type::F64V});
  const mj::Block s1_kbody = b.block();
  const mj::Block s1_store = b.block({mj::Type::F64V});

  const mj::Block sc_hdr = b.block({mj::Type::I64});
  const mj::Block sc_body = b.block();
  const mj::Block sc_init0 = b.block();
  const mj::Block sc_load = b.block();
  const mj::Block sc_khdr =
      b.block({mj::Type::I64, mj::Type::I64, mj::Type::F64});
  const mj::Block sc_kbody = b.block();
  const mj::Block sc_store = b.block({mj::Type::F64});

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

  // 4-vector strip loop
  b.set_block(s4_hdr);
  const mj::Value i4 = b.param(s4_hdr, 0);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i4, b.ci64(strip)), m), s4_body, {},
            s1_hdr, {i4});

  b.set_block(s4_body);
  const mj::Value i4_bytes = b.shl(i4, b.ci64(3));
  const mj::Value e4_ptr = b.add(eta, i4_bytes);
  const mj::Value x4_ptr = b.add(x_k0_base, i4_bytes);
  b.br_cond(is_first, s4_init0, {}, s4_load, {});

  b.set_block(s4_init0);
  const mj::Value b0_4 = b.splat(b.load(mj::Type::F64, beta, 0, tag_b));
  const mj::Value e0_i = b.mul(b.load(mj::Type::F64V, x4_ptr, 0, tag_x), b0_4);
  const mj::Value e1_i =
      b.mul(b.load(mj::Type::F64V, x4_ptr, lanes * 8, tag_x), b0_4);
  const mj::Value e2_i =
      b.mul(b.load(mj::Type::F64V, x4_ptr, 2 * lanes * 8, tag_x), b0_4);
  const mj::Value e3_i =
      b.mul(b.load(mj::Type::F64V, x4_ptr, 3 * lanes * 8, tag_x), b0_4);
  b.br(s4_khdr, {b.ci64(1), b.add(x4_ptr, ldX_bytes), e0_i, e1_i, e2_i, e3_i});

  b.set_block(s4_load);
  const mj::Value e0_l = b.load(mj::Type::F64V, e4_ptr, 0, tag_e);
  const mj::Value e1_l = b.load(mj::Type::F64V, e4_ptr, lanes * 8, tag_e);
  const mj::Value e2_l = b.load(mj::Type::F64V, e4_ptr, 2 * lanes * 8, tag_e);
  const mj::Value e3_l = b.load(mj::Type::F64V, e4_ptr, 3 * lanes * 8, tag_e);
  b.br(s4_khdr, {k0, x4_ptr, e0_l, e1_l, e2_l, e3_l});

  b.set_block(s4_khdr);
  const mj::Value k4 = b.param(s4_khdr, 0);
  const mj::Value xk4 = b.param(s4_khdr, 1);
  const mj::Value a0 = b.param(s4_khdr, 2);
  const mj::Value a1 = b.param(s4_khdr, 3);
  const mj::Value a2 = b.param(s4_khdr, 4);
  const mj::Value a3 = b.param(s4_khdr, 5);
  b.br_cond(b.cmp(mj::Cond::Lt, k4, k1), s4_kbody, {}, s4_store,
            {a0, a1, a2, a3});

  b.set_block(s4_kbody);
  const mj::Value bk4 = b.splat(b.load_idx(mj::Type::F64, beta, k4, 3, tag_b));
  const mj::Value n0 =
      emit_madd(b, use_fma, b.load(mj::Type::F64V, xk4, 0, tag_x), bk4, a0);
  const mj::Value n1 = emit_madd(
      b, use_fma, b.load(mj::Type::F64V, xk4, lanes * 8, tag_x), bk4, a1);
  const mj::Value n2 = emit_madd(
      b, use_fma, b.load(mj::Type::F64V, xk4, 2 * lanes * 8, tag_x), bk4, a2);
  const mj::Value n3 = emit_madd(
      b, use_fma, b.load(mj::Type::F64V, xk4, 3 * lanes * 8, tag_x), bk4, a3);
  b.br(s4_khdr, {b.add(k4, b.ci64(1)), b.add(xk4, ldX_bytes), n0, n1, n2, n3});

  b.set_block(s4_store);
  b.store(b.param(s4_store, 0), e4_ptr, 0, tag_e);
  b.store(b.param(s4_store, 1), e4_ptr, lanes * 8, tag_e);
  b.store(b.param(s4_store, 2), e4_ptr, 2 * lanes * 8, tag_e);
  b.store(b.param(s4_store, 3), e4_ptr, 3 * lanes * 8, tag_e);
  b.br(s4_hdr, {b.add(i4, b.ci64(strip))});

  // 1-vector tail loop
  b.set_block(s1_hdr);
  const mj::Value i1 = b.param(s1_hdr, 0);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i1, b.ci64(lanes)), m), s1_body, {},
            sc_hdr, {i1});

  b.set_block(s1_body);
  const mj::Value i1_bytes = b.shl(i1, b.ci64(3));
  const mj::Value e1_ptr = b.add(eta, i1_bytes);
  const mj::Value x1_ptr = b.add(x_k0_base, i1_bytes);
  b.br_cond(is_first, s1_init0, {}, s1_load, {});

  b.set_block(s1_init0);
  const mj::Value b0_1 = b.splat(b.load(mj::Type::F64, beta, 0, tag_b));
  const mj::Value v0_i = b.mul(b.load(mj::Type::F64V, x1_ptr, 0, tag_x), b0_1);
  b.br(s1_khdr, {b.ci64(1), b.add(x1_ptr, ldX_bytes), v0_i});

  b.set_block(s1_load);
  const mj::Value v0_l = b.load(mj::Type::F64V, e1_ptr, 0, tag_e);
  b.br(s1_khdr, {k0, x1_ptr, v0_l});

  b.set_block(s1_khdr);
  const mj::Value k1i = b.param(s1_khdr, 0);
  const mj::Value xk1 = b.param(s1_khdr, 1);
  const mj::Value va = b.param(s1_khdr, 2);
  b.br_cond(b.cmp(mj::Cond::Lt, k1i, k1), s1_kbody, {}, s1_store, {va});

  b.set_block(s1_kbody);
  const mj::Value bk1 = b.splat(b.load_idx(mj::Type::F64, beta, k1i, 3, tag_b));
  const mj::Value vn =
      emit_madd(b, use_fma, b.load(mj::Type::F64V, xk1, 0, tag_x), bk1, va);
  b.br(s1_khdr, {b.add(k1i, b.ci64(1)), b.add(xk1, ldX_bytes), vn});

  b.set_block(s1_store);
  b.store(b.param(s1_store, 0), e1_ptr, 0, tag_e);
  b.br(s1_hdr, {b.add(i1, b.ci64(lanes))});

  // Scalar tail loop
  b.set_block(sc_hdr);
  const mj::Value ic = b.param(sc_hdr, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, ic, m), sc_body, {}, k0_hdr, {k1});

  b.set_block(sc_body);
  const mj::Value ic_bytes = b.shl(ic, b.ci64(3));
  const mj::Value ec_ptr = b.add(eta, ic_bytes);
  const mj::Value xc_ptr = b.add(x_k0_base, ic_bytes);
  b.br_cond(is_first, sc_init0, {}, sc_load, {});

  b.set_block(sc_init0);
  const mj::Value b0_s = b.load(mj::Type::F64, beta, 0, tag_b);
  const mj::Value sc_i = b.mul(b.load(mj::Type::F64, xc_ptr, 0, tag_x), b0_s);
  b.br(sc_khdr, {b.ci64(1), b.add(xc_ptr, ldX_bytes), sc_i});

  b.set_block(sc_load);
  b.br(sc_khdr, {k0, xc_ptr, b.load(mj::Type::F64, ec_ptr, 0, tag_e)});

  b.set_block(sc_khdr);
  const mj::Value kc = b.param(sc_khdr, 0);
  const mj::Value xkc = b.param(sc_khdr, 1);
  const mj::Value sa = b.param(sc_khdr, 2);
  b.br_cond(b.cmp(mj::Cond::Lt, kc, k1), sc_kbody, {}, sc_store, {sa});

  b.set_block(sc_kbody);
  const mj::Value bkc = b.load_idx(mj::Type::F64, beta, kc, 3, tag_b);
  const mj::Value sn =
      emit_madd(b, use_fma, b.load(mj::Type::F64, xkc, 0, tag_x), bkc, sa);
  b.br(sc_khdr, {b.add(kc, b.ci64(1)), b.add(xkc, ldX_bytes), sn});

  b.set_block(sc_store);
  b.store(b.param(sc_store, 0), ec_ptr, 0, tag_e);
  b.br(sc_hdr, {b.add(ic, b.ci64(1))});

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
  const mj::Value all_ones_mv = b.bitcast(b.splat(b.ci64(-1)), mj::Type::MV);
  const mj::Value zero_mv = b.bitcast(b.splat(b.ci64(0)), mj::Type::MV);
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

  const mj::Block e_v2hdr = b.block({mj::Type::I64, mj::Type::MV});
  const mj::Block e_v2body = b.block();
  const mj::Block e_vhdr = b.block({mj::Type::I64, mj::Type::MV});
  const mj::Block e_vbody = b.block();
  const mj::Block e_to_tail = b.block();
  const mj::Block e_thdr = b.block({mj::Type::I64, mj::Type::I32});
  const mj::Block e_tbody = b.block();
  const mj::Block e_done = b.block({mj::Type::I32});

  b.br(e_v2hdr, {b.ci64(0), zero_mv});

  b.set_block(e_v2hdr);
  const mj::Value e2i = b.param(e_v2hdr, 0);
  const mj::Value e2out = b.param(e_v2hdr, 1);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(e2i, b.ci64(2 * lanes)), m), e_v2body, {},
            e_vhdr, {e2i, e2out});

  b.set_block(e_v2body);
  const mj::Value e2off = b.shl(e2i, b.ci64(3));
  const mj::Value av0 =
      b.abs(b.load(mj::Type::F64V, b.add(yt, e2off), 0, tag_yt));
  const mj::Value av1 =
      b.abs(b.load(mj::Type::F64V, b.add(yt, e2off), lanes * 8, tag_yt));
  const mj::Value in0 = b.cmp(mj::Cond::Le, av0, cut_v);
  const mj::Value in1 = b.cmp(mj::Cond::Le, av1, cut_v);
  const mj::Value ac0 = b.vselect(in0, av0, cut_v);
  const mj::Value ac1 = b.vselect(in1, av1, cut_v);
  const mj::Value uv0 = emit_exp(b.neg(ac0));
  const mj::Value uv1 = emit_exp(b.neg(ac1));
  b.store(uv0, b.add(d, e2off), 0, tag_d);
  b.store(uv1, b.add(d, e2off), lanes * 8, tag_d);
  const mj::Value both_out = b.bxor(b.band(in0, in1), all_ones_mv);
  b.br(e_v2hdr, {b.add(e2i, b.ci64(2 * lanes)), b.bor(e2out, both_out)});

  b.set_block(e_vhdr);
  const mj::Value ei = b.param(e_vhdr, 0);
  const mj::Value eout = b.param(e_vhdr, 1);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(ei, b.ci64(lanes)), m), e_vbody, {},
            e_to_tail, {});

  b.set_block(e_vbody);
  const mj::Value eoff = b.shl(ei, b.ci64(3));
  const mj::Value av =
      b.abs(b.load(mj::Type::F64V, b.add(yt, eoff), 0, tag_yt));
  const mj::Value in = b.cmp(mj::Cond::Le, av, cut_v);  // false for NaN
  const mj::Value ac = b.vselect(in, av, cut_v);
  b.store(emit_exp(b.neg(ac)), b.add(d, eoff), 0, tag_d);
  b.br(e_vhdr,
       {b.add(ei, b.ci64(lanes)), b.bor(eout, b.bxor(in, all_ones_mv))});

  b.set_block(e_to_tail);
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

// Plain lp_d path (no sums updated, returns 0).
void emit_bern_plain_path(mj::Builder& b, int lanes, bool use_fma,
                          mj::Block plain_vhdr, mj::Value yt, mj::Value sign,
                          mj::Value lp, mj::Value d, mj::Value m,
                          mj::MemTag tag_yt, mj::MemTag tag_sg,
                          mj::MemTag tag_lp, mj::MemTag tag_d) {
  const mj::Block plain_vbody = b.block();
  const mj::Block plain_thdr = b.block({mj::Type::I64});
  const mj::Block plain_tbody = b.block();
  const mj::Block ret_zero = b.block();

  b.set_block(plain_vhdr);
  const mj::Value pi = b.param(plain_vhdr, 0);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(pi, b.ci64(lanes)), m), plain_vbody, {},
            plain_thdr, {pi});

  b.set_block(plain_vbody);
  const mj::Value poff = b.shl(pi, b.ci64(3));
  mj::Value plp, pdv;
  emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, poff), 0, tag_yt),
                     b.load(mj::Type::F64V, b.add(d, poff), 0, tag_d),
                     b.load(mj::Type::F64V, b.add(sign, poff), 0, tag_sg),
                     use_fma, plp, pdv);
  b.store(plp, b.add(lp, poff), 0, tag_lp);
  b.store(pdv, b.add(d, poff), 0, tag_d);
  b.br(plain_vhdr, {b.add(pi, b.ci64(lanes))});

  b.set_block(plain_thdr);
  const mj::Value pti = b.param(plain_thdr, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, pti, m), plain_tbody, {}, ret_zero, {});

  b.set_block(plain_tbody);
  mj::Value ptlp, ptdv;
  emit_bern_lp_d_vec(b, b.splat(b.load_idx(mj::Type::F64, yt, pti, 3, tag_yt)),
                     b.splat(b.load_idx(mj::Type::F64, d, pti, 3, tag_d)),
                     b.splat(b.load_idx(mj::Type::F64, sign, pti, 3, tag_sg)),
                     use_fma, ptlp, ptdv);
  b.store_idx(b.extract(ptlp, 0), lp, pti, 3, tag_lp);
  b.store_idx(b.extract(ptdv, 0), d, pti, 3, tag_d);
  b.br(plain_thdr, {b.add(pti, b.ci64(1))});

  b.set_block(ret_zero);
  b.ret(b.ci32(0));
}

// Scalar tail loop for fused-sums path (returns 1).
void emit_bern_tail_loop(mj::Builder& b, bool use_fma, mj::Block tail_hdr,
                         mj::Value yt, mj::Value sign, mj::Value lp,
                         mj::Value d, mj::Value m, mj::MemTag tag_yt,
                         mj::MemTag tag_sg, mj::MemTag tag_lp,
                         mj::MemTag tag_d) {
  const mj::Block tail_body = b.block();
  const mj::Block ret_one = b.block();

  b.set_block(tail_hdr);
  const mj::Value stt = b.param(tail_hdr, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, stt, m), tail_body, {}, ret_one, {});

  b.set_block(tail_body);
  mj::Value tlv, tdv;
  emit_bern_lp_d_vec(b, b.splat(b.load_idx(mj::Type::F64, yt, stt, 3, tag_yt)),
                     b.splat(b.load_idx(mj::Type::F64, d, stt, 3, tag_d)),
                     b.splat(b.load_idx(mj::Type::F64, sign, stt, 3, tag_sg)),
                     use_fma, tlv, tdv);
  b.store_idx(b.extract(tlv, 0), lp, stt, 3, tag_lp);
  b.store_idx(b.extract(tdv, 0), d, stt, 3, tag_d);
  b.br(tail_hdr, {b.add(stt, b.ci64(1))});

  b.set_block(ret_one);
  b.ret(b.ci32(1));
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
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I32, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64},
                    0b1110101111};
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

  const mj::MemTag tag_yt{1, true, false};
  const mj::MemTag tag_sg{2, true, false};
  const mj::MemTag tag_lp{3, false, false};
  const mj::MemTag tag_d{4, false, false};
  const mj::MemTag tag_x{5, true, false};
  const mj::MemTag tag_sum{7, false, false};

  // Load x column pointers once.
  mj::Value x_ptr[8];
  for (int c = 0; c < n_cols; ++c)
    x_ptr[c] = b.load(mj::Type::I64, x_cols, c * 8, tag_x);

  const mj::Value any_outside =
      emit_bern_exp_pass(b, lanes, use_fma, yt, d, m, tag_yt, tag_d,
                         target.avx2 || target.isa == mj::Isa::A64);

  // --- Loop 2: branch to fused-sums path or plain lp_d path ---
  const mj::Value can_sum = b.band(b.cmp(mj::Cond::Ne, do_sums, b.ci32(0)),
                                   b.cmp(mj::Cond::Eq, any_outside, b.ci32(0)));

  const mj::Block sum_entry = b.block();
  const mj::Block plain_vhdr = b.block({mj::Type::I64});
  b.br_cond(can_sum, sum_entry, {}, plain_vhdr, {b.ci64(0)});

  emit_bern_plain_path(b, lanes, use_fma, plain_vhdr, yt, sign, lp, d, m,
                       tag_yt, tag_sg, tag_lp, tag_d);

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
  if (lanes == 4) {
    init_args.push_back(b.load(mj::Type::F64V, lps4, 0, tag_sum));
    init_args.push_back(b.load(mj::Type::F64V, ds4, 0, tag_sum));
    if (n_cols > 0) {
      const mj::Value z0 = b.splat(b.cf64(0.0));
      init_args.push_back(z0);  // shared |x| sum
      for (int c = 0; c < n_cols; ++c) {
        mj::Value acc =
            b.insert(z0, b.load(mj::Type::F64, cols_p, c * 16, tag_sum), 0);
        acc = b.insert(acc, b.load(mj::Type::F64, cols_p, c * 16 + 8, tag_sum),
                       1);
        init_args.push_back(acc);
      }
    }
  } else {
    init_args.push_back(b.load(mj::Type::F64V, lps4, 0, tag_sum));
    init_args.push_back(b.load(mj::Type::F64V, lps4, 16, tag_sum));
    init_args.push_back(b.load(mj::Type::F64V, ds4, 0, tag_sum));
    init_args.push_back(b.load(mj::Type::F64V, ds4, 16, tag_sum));
    for (int c = 0; c < n_cols; ++c)
      init_args.push_back(b.load(mj::Type::F64V, cols_p, c * 16, tag_sum));
  }
  b.br(sum_hdr, init_args);

  b.set_block(sum_hdr);
  const mj::Value si = b.param(sum_hdr, 0);
  std::vector<mj::Value> s_cur(sum_params.size());
  for (size_t k = 0; k < sum_params.size(); ++k)
    s_cur[k] = b.param(sum_hdr, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Le, b.add(si, b.ci64(4)), m), sum_body, {},
            sum_pair, s_cur);

  b.set_block(sum_body);
  std::vector<mj::Value> s_next = s_cur;
  s_next[0] = b.add(si, b.ci64(4));
  const mj::Value soff = b.shl(si, b.ci64(3));
  if (lanes == 4) {
    mj::Value lv, dv;
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, soff), 0, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, soff), 0, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, soff), 0, tag_sg),
                       use_fma, lv, dv);
    b.store(lv, b.add(lp, soff), 0, tag_lp);
    b.store(dv, b.add(d, soff), 0, tag_d);
    s_next[1] = b.add(s_cur[1], lv);
    s_next[2] = b.add(s_cur[2], dv);
    if (n_cols > 0) {
      mj::Value x_abs = s_cur[3];
      for (int c = 0; c < n_cols; ++c) {
        const mj::Value xv =
            b.load(mj::Type::F64V, b.add(x_ptr[c], soff), 0, tag_x);
        s_next[col_base + c] =
            emit_madd(b, use_fma, xv, dv, s_cur[col_base + c]);
        x_abs = b.add(x_abs, b.abs(xv));
      }
      s_next[3] = x_abs;
    }
  } else {
    mj::Value l0, d0, l1, d1;
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, soff), 0, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, soff), 0, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, soff), 0, tag_sg),
                       use_fma, l0, d0);
    b.store(l0, b.add(lp, soff), 0, tag_lp);
    b.store(d0, b.add(d, soff), 0, tag_d);
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, soff), 16, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, soff), 16, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, soff), 16, tag_sg),
                       use_fma, l1, d1);
    b.store(l1, b.add(lp, soff), 16, tag_lp);
    b.store(d1, b.add(d, soff), 16, tag_d);
    s_next[1] = b.add(s_cur[1], l0);
    s_next[2] = b.add(s_cur[2], l1);
    s_next[3] = b.add(s_cur[3], d0);
    s_next[4] = b.add(s_cur[4], d1);
    for (int c = 0; c < n_cols; ++c) {
      const mj::Value x0 =
          b.load(mj::Type::F64V, b.add(x_ptr[c], soff), 0, tag_x);
      const mj::Value x1 =
          b.load(mj::Type::F64V, b.add(x_ptr[c], soff), 16, tag_x);
      mj::Value vc = emit_madd(b, use_fma, x0, d0, s_cur[5 + c]);
      vc = emit_madd(b, use_fma, x1, d1, vc);
      s_next[5 + c] = vc;
    }
  }
  b.br(sum_hdr, s_next);

  // Optional leftover pair (columns only; Redux4 reads tail from lp/d)
  b.set_block(sum_pair);
  std::vector<mj::Value> sp_cur(sum_params.size());
  for (size_t k = 0; k < sum_params.size(); ++k)
    sp_cur[k] = b.param(sum_pair, static_cast<int>(k));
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
          b, b.splat(b.load(mj::Type::F64, b.add(yt, spoff), disp, tag_yt)),
          b.splat(b.load(mj::Type::F64, b.add(d, spoff), disp, tag_d)),
          b.splat(b.load(mj::Type::F64, b.add(sign, spoff), disp, tag_sg)),
          use_fma, lv, dv);
      const mj::Value ls = b.extract(lv, 0);
      ds_pair[j] = b.extract(dv, 0);
      b.store(ls, b.add(lp, spoff), disp, tag_lp);
      b.store(ds_pair[j], b.add(d, spoff), disp, tag_d);
    }
    if (n_cols > 0) {
      mj::Value x_abs = sp_cur[3];
      for (int c = 0; c < n_cols; ++c) {
        const mj::Value xp = b.add(x_ptr[c], spoff);
        const mj::Value x0 = b.load(mj::Type::F64, xp, 0, tag_x);
        const mj::Value x1 = b.load(mj::Type::F64, xp, 8, tag_x);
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
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, spoff), 0, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, spoff), 0, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, spoff), 0, tag_sg),
                       use_fma, lv, dv);
    b.store(lv, b.add(lp, spoff), 0, tag_lp);
    b.store(dv, b.add(d, spoff), 0, tag_d);
    for (int c = 0; c < n_cols; ++c) {
      const mj::Value xv =
          b.load(mj::Type::F64V, b.add(x_ptr[c], spoff), 0, tag_x);
      sp_next[5 + c] = emit_madd(b, use_fma, xv, dv, sp_cur[5 + c]);
    }
  }
  b.br(sum_store, sp_next);

  b.set_block(sum_store);
  const mj::Value sti = b.param(sum_store, 0);
  if (lanes == 4) {
    b.store(b.param(sum_store, 1), lps4, 0, tag_sum);
    b.store(b.param(sum_store, 2), ds4, 0, tag_sum);
    if (n_cols > 0) {
      const mj::Block sum_store_ok = b.block();
      const mj::Block sum_recompute = b.block();
      b.set_cold(sum_recompute);
      const mj::Value fmax = b.cf64(1.7976931348623157e+308);
      const mj::Value four_u = b.cf64(0x1.0p-51);
      const mj::Value tol_rel = b.cf64(1e-9);
      mj::Value s_abs = b.hadd(b.param(sum_store, 3));
      for (int c = 0; c < n_cols; ++c) {
        s_abs =
            b.add(s_abs, b.abs(b.load(mj::Type::F64, cols_p, c * 16, tag_sum)));
        s_abs = b.add(
            s_abs, b.abs(b.load(mj::Type::F64, cols_p, c * 16 + 8, tag_sum)));
      }
      const mj::Value err_bound = b.mul(b.mul(b.i64_to_f64(m), four_u), s_abs);
      mj::Value all_ok = b.cmp(mj::Cond::Le, b.abs(s_abs), fmax);
      all_ok = b.band(all_ok, b.cmp(mj::Cond::Le, b.abs(err_bound), fmax));
      mj::Value evens[8];
      mj::Value odds[8];
      for (int c = 0; c < n_cols; ++c) {
        const mj::Value acc = b.param(sum_store, col_base + c);
        const mj::Value e = b.add(b.extract(acc, 0), b.extract(acc, 2));
        const mj::Value o = b.add(b.extract(acc, 1), b.extract(acc, 3));
        const mj::Value acomb = b.abs(b.add(e, o));
        evens[c] = e;
        odds[c] = o;
        all_ok = b.band(all_ok, b.cmp(mj::Cond::Le, b.abs(e), fmax));
        all_ok = b.band(all_ok, b.cmp(mj::Cond::Le, b.abs(o), fmax));
        all_ok = b.band(all_ok, b.cmp(mj::Cond::Le, acomb, fmax));
        all_ok = b.band(all_ok,
                        b.cmp(mj::Cond::Le, err_bound, b.mul(tol_rel, acomb)));
      }
      b.br_cond(all_ok, sum_store_ok, {}, sum_recompute, {});

      b.set_block(sum_store_ok);
      for (int c = 0; c < n_cols; ++c) {
        b.store(evens[c], cols_p, c * 16, tag_sum);
        b.store(odds[c], cols_p, c * 16 + 8, tag_sum);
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
      const mj::Value rc_xp = b.load_idx(mj::Type::I64, x_cols, rc_c, 3, tag_x);
      const mj::Value rc_a0 =
          b.load(mj::Type::F64, b.add(cols_p, rc_coff), 0, tag_sum);
      const mj::Value rc_a1 =
          b.load(mj::Type::F64, b.add(cols_p, rc_coff), 8, tag_sum);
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
          b, use_fma, b.load(mj::Type::F64, b.add(rc_xp, roff), 0, tag_x),
          b.load(mj::Type::F64, b.add(d, roff), 0, tag_d), cur0);
      const mj::Value nx1 = emit_madd(
          b, use_fma, b.load(mj::Type::F64, b.add(rc_xp, roff), 8, tag_x),
          b.load(mj::Type::F64, b.add(d, roff), 8, tag_d), cur1);
      b.br(rc_ihdr, {b.add(rc_i, b.ci64(2)), nx0, nx1});

      b.set_block(rc_cstore);
      b.store(b.param(rc_cstore, 0), b.add(cols_p, rc_coff), 0, tag_sum);
      b.store(b.param(rc_cstore, 1), b.add(cols_p, rc_coff), 8, tag_sum);
      b.br(rc_chdr, {b.add(rc_c, b.ci64(1))});
    } else {
      b.br(sum_tail, {sti});
    }
  } else {
    b.store(b.param(sum_store, 1), lps4, 0, tag_sum);
    b.store(b.param(sum_store, 2), lps4, 16, tag_sum);
    b.store(b.param(sum_store, 3), ds4, 0, tag_sum);
    b.store(b.param(sum_store, 4), ds4, 16, tag_sum);
    for (int c = 0; c < n_cols; ++c)
      b.store(b.param(sum_store, 5 + c), cols_p, c * 16, tag_sum);
    b.br(sum_tail, {sti});
  }

  emit_bern_tail_loop(b, use_fma, sum_tail, yt, sign, lp, d, m, tag_yt, tag_sg,
                      tag_lp, tag_d);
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
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I32,
                     mj::Type::I64, mj::Type::I64, mj::Type::I64},
                    0b11100101111};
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

  const mj::MemTag tag_yt{1, true, false};
  const mj::MemTag tag_sg{2, true, false};
  const mj::MemTag tag_lp{3, false, false};
  const mj::MemTag tag_d{4, false, false};
  const mj::MemTag tag_x{5, true, false};
  const mj::MemTag tag_sum{7, false, false};

  const mj::Value any_out =
      emit_bern_exp_pass(b, lanes, use_fma, yt, d, m, tag_yt, tag_d,
                         target.avx2 || target.isa == mj::Isa::A64);

  const mj::Value can_sum = b.band(b.cmp(mj::Cond::Ne, do_sums, b.ci32(0)),
                                   b.cmp(mj::Cond::Eq, any_out, b.ci32(0)));

  const mj::Block sum_entry = b.block();
  const mj::Block plain_vhdr = b.block({mj::Type::I64});
  b.br_cond(can_sum, sum_entry, {}, plain_vhdr, {b.ci64(0)});

  emit_bern_plain_path(b, lanes, use_fma, plain_vhdr, yt, sign, lp, d, m,
                       tag_yt, tag_sg, tag_lp, tag_d);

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
  if (lanes == 4) {
    init.push_back(b.load(mj::Type::F64V, lps4, 0, tag_sum));
    init.push_back(b.load(mj::Type::F64V, ds4, 0, tag_sum));
    init.push_back(b.load(mj::Type::F64V, p8, 0, tag_sum));
    init.push_back(b.load(mj::Type::F64V, p8, 32, tag_sum));
  } else {
    init.push_back(b.load(mj::Type::F64V, lps4, 0, tag_sum));
    init.push_back(b.load(mj::Type::F64V, lps4, 16, tag_sum));
    init.push_back(b.load(mj::Type::F64V, ds4, 0, tag_sum));
    init.push_back(b.load(mj::Type::F64V, ds4, 16, tag_sum));
    for (int q = 0; q < 4; ++q)
      init.push_back(b.load(mj::Type::F64V, p8, q * 16, tag_sum));
  }
  b.br(s8_hdr, init);

  b.set_block(s8_hdr);
  std::vector<mj::Value> cur(s_types.size());
  for (size_t k = 0; k < s_types.size(); ++k)
    cur[k] = b.param(s8_hdr, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Le, b.add(cur[0], b.ci64(8)), inner8_end), s8_body,
            {}, s4_hdr, cur);

  b.set_block(s8_body);
  std::vector<mj::Value> nxt = cur;
  nxt[0] = b.add(cur[0], b.ci64(8));
  const mj::Value off8 = b.shl(cur[0], b.ci64(3));
  if (lanes == 4) {
    mj::Value l0, d0, l1, d1;
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, off8), 0, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, off8), 0, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, off8), 0, tag_sg),
                       use_fma, l0, d0);
    b.store(l0, b.add(lp, off8), 0, tag_lp);
    b.store(d0, b.add(d, off8), 0, tag_d);
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, off8), 32, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, off8), 32, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, off8), 32, tag_sg),
                       use_fma, l1, d1);
    b.store(l1, b.add(lp, off8), 32, tag_lp);
    b.store(d1, b.add(d, off8), 32, tag_d);
    nxt[1] = b.add(b.add(cur[1], l0), l1);
    nxt[2] = b.add(b.add(cur[2], d0), d1);
    nxt[3] =
        emit_madd(b, use_fma, b.load(mj::Type::F64V, b.add(x0, off8), 0, tag_x),
                  d0, cur[3]);
    nxt[4] = emit_madd(b, use_fma,
                       b.load(mj::Type::F64V, b.add(x0, off8), 32, tag_x), d1,
                       cur[4]);
  } else {
    mj::Value lv[4], dv[4];
    for (int q = 0; q < 4; ++q) {
      const int32_t disp = q * 16;
      emit_bern_lp_d_vec(
          b, b.load(mj::Type::F64V, b.add(yt, off8), disp, tag_yt),
          b.load(mj::Type::F64V, b.add(d, off8), disp, tag_d),
          b.load(mj::Type::F64V, b.add(sign, off8), disp, tag_sg), use_fma,
          lv[q], dv[q]);
      b.store(lv[q], b.add(lp, off8), disp, tag_lp);
      b.store(dv[q], b.add(d, off8), disp, tag_d);
      nxt[5 + q] = emit_madd(
          b, use_fma, b.load(mj::Type::F64V, b.add(x0, off8), disp, tag_x),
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
  std::vector<mj::Value> c4(s_types.size());
  for (size_t k = 0; k < s_types.size(); ++k)
    c4[k] = b.param(s4_hdr, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Le, b.add(c4[0], b.ci64(4)), m), s4_body, {},
            s_store, c4);

  b.set_block(s4_body);
  std::vector<mj::Value> n4 = c4;
  n4[0] = b.add(c4[0], b.ci64(4));
  const mj::Value off4 = b.shl(c4[0], b.ci64(3));
  if (lanes == 4) {
    mj::Value l0, d0;
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, off4), 0, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, off4), 0, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, off4), 0, tag_sg),
                       use_fma, l0, d0);
    b.store(l0, b.add(lp, off4), 0, tag_lp);
    b.store(d0, b.add(d, off4), 0, tag_d);
    n4[1] = b.add(c4[1], l0);
    n4[2] = b.add(c4[2], d0);
  } else {
    mj::Value l0, d0, l1, d1;
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, off4), 0, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, off4), 0, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, off4), 0, tag_sg),
                       use_fma, l0, d0);
    b.store(l0, b.add(lp, off4), 0, tag_lp);
    b.store(d0, b.add(d, off4), 0, tag_d);
    emit_bern_lp_d_vec(b, b.load(mj::Type::F64V, b.add(yt, off4), 16, tag_yt),
                       b.load(mj::Type::F64V, b.add(d, off4), 16, tag_d),
                       b.load(mj::Type::F64V, b.add(sign, off4), 16, tag_sg),
                       use_fma, l1, d1);
    b.store(l1, b.add(lp, off4), 16, tag_lp);
    b.store(d1, b.add(d, off4), 16, tag_d);
    n4[1] = b.add(c4[1], l0);
    n4[2] = b.add(c4[2], l1);
    n4[3] = b.add(c4[3], d0);
    n4[4] = b.add(c4[4], d1);
  }
  b.br(s4_hdr, n4);

  b.set_block(s_store);
  const mj::Value sti = b.param(s_store, 0);
  if (lanes == 4) {
    b.store(b.param(s_store, 1), lps4, 0, tag_sum);
    b.store(b.param(s_store, 2), ds4, 0, tag_sum);
    b.store(b.param(s_store, 3), p8, 0, tag_sum);
    b.store(b.param(s_store, 4), p8, 32, tag_sum);
  } else {
    b.store(b.param(s_store, 1), lps4, 0, tag_sum);
    b.store(b.param(s_store, 2), lps4, 16, tag_sum);
    b.store(b.param(s_store, 3), ds4, 0, tag_sum);
    b.store(b.param(s_store, 4), ds4, 16, tag_sum);
    for (int q = 0; q < 4; ++q)
      b.store(b.param(s_store, 5 + q), p8, q * 16, tag_sum);
  }
  b.br(s_tail, {sti});

  emit_bern_tail_loop(b, use_fma, s_tail, yt, sign, lp, d, m, tag_yt, tag_sg,
                      tag_lp, tag_d);
  return mj::compile(fn, target, code, err);
}

// --- 7. poisson_log_block (2x unrolled, branchless vector loop) ------------

bool build_poisson_block(const mj::Target& target, mj::Code& code,
                         std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = kBlockMathHasFma && target.has_fma;

  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I64},
                    0b1011111};
  mj::Builder b(fn, lanes, sig);

  const mj::Value eta = b.arg(0);
  const mj::Value al = b.arg(1);
  const mj::Value y = b.arg(2);
  const mj::Value lp = b.arg(3);
  const mj::Value d = b.arg(4);
  const mj::Value m = b.arg(5);
  const mj::Value tab = b.arg(6);

  const mj::MemTag tag_eta{1, true, false};
  const mj::MemTag tag_al{2, true, false};
  const mj::MemTag tag_y{3, true, false};
  const mj::MemTag tag_lp{4, false, false};
  const mj::MemTag tag_d{5, false, false};
  const mj::MemTag tag_tab{6, true, true};

  const mj::Value c700 = b.splat(b.cf64(700.0));
  const mj::Value zero_v = b.splat(b.cf64(0.0));
  const mj::Value all_ones_mv = b.bitcast(b.splat(b.ci64(-1)), mj::Type::MV);
  const mj::Value zero_mv = b.bitcast(b.splat(b.ci64(0)), mj::Type::MV);

  const mj::Block v2hdr = b.block({mj::Type::I64, mj::Type::MV});
  const mj::Block v2body = b.block();
  const mj::Block vhdr = b.block({mj::Type::I64, mj::Type::MV});
  const mj::Block vbody = b.block();
  const mj::Block fix_chk = b.block();
  const mj::Block fix_call = b.block();
  const mj::Block thdr = b.block({mj::Type::I64});
  const mj::Block tbody = b.block();
  const mj::Block done = b.block();

  b.set_cold(fix_call);

  auto emit_step = [&](mj::Value off8, mj::Value off4, int32_t disp8,
                       int32_t disp4) -> mj::Value {
    const mj::Value theta =
        b.add(b.load(mj::Type::F64V, b.add(eta, off8), disp8, tag_eta),
              b.load(mj::Type::F64V, b.add(al, off8), disp8, tag_al));
    const mj::Value in = b.cmp(mj::Cond::Le, b.abs(theta), c700);
    const mj::Value th_safe = b.vselect(in, theta, zero_v);
    const mj::Value ev =
        emit_exp_tab(b, target, th_safe, tab, tag_tab, use_fma);
    mj::Value yv = b.splat(b.cf64(0.0));
    for (int l = 0; l < lanes; ++l) {
      const mj::Value ys = b.i32_to_f64(
          b.load(mj::Type::I32, b.add(y, off4), disp4 + l * 4, tag_y));
      yv = (l == 0) ? b.splat(ys) : b.insert(yv, ys, l);
    }
    b.store(b.sub(b.mul(yv, theta), ev), b.add(lp, off8), disp8, tag_lp);
    b.store(b.sub(yv, ev), b.add(d, off8), disp8, tag_d);
    return in;
  };

  b.br(v2hdr, {b.ci64(0), zero_mv});

  b.set_block(v2hdr);
  const mj::Value i2 = b.param(v2hdr, 0);
  const mj::Value out2 = b.param(v2hdr, 1);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i2, b.ci64(2 * lanes)), m), v2body, {},
            vhdr, {i2, out2});

  b.set_block(v2body);
  const mj::Value off8_2 = b.shl(i2, b.ci64(3));
  const mj::Value off4_2 = b.shl(i2, b.ci64(2));
  const mj::Value in0 = emit_step(off8_2, off4_2, 0, 0);
  const mj::Value in1 = emit_step(off8_2, off4_2, lanes * 8, lanes * 4);
  const mj::Value any_bad2 = b.bxor(b.band(in0, in1), all_ones_mv);
  b.br(v2hdr, {b.add(i2, b.ci64(2 * lanes)), b.bor(out2, any_bad2)});

  b.set_block(vhdr);
  const mj::Value i = b.param(vhdr, 0);
  const mj::Value out1 = b.param(vhdr, 1);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i, b.ci64(lanes)), m), vbody, {}, fix_chk,
            {});

  b.set_block(vbody);
  const mj::Value off8 = b.shl(i, b.ci64(3));
  const mj::Value off4 = b.shl(i, b.ci64(2));
  const mj::Value in = emit_step(off8, off4, 0, 0);
  b.br(vhdr, {b.add(i, b.ci64(lanes)), b.bor(out1, b.bxor(in, all_ones_mv))});

  b.set_block(fix_chk);
  b.br_cond(b.any(out1), fix_call, {}, thdr, {i});

  b.set_block(fix_call);
  b.call(reinterpret_cast<const void*>(&helper_poisson_fixup),
         mj::sig_of(&helper_poisson_fixup), {eta, al, y, lp, d, i}, false);
  b.br(thdr, {i});

  b.set_block(thdr);
  const mj::Value ti = b.param(thdr, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, ti, m), tbody, {}, done, {});

  b.set_block(tbody);
  const mj::Value ths = b.add(b.load_idx(mj::Type::F64, eta, ti, 3, tag_eta),
                              b.load_idx(mj::Type::F64, al, ti, 3, tag_al));
  const mj::Value es =
      b.call(reinterpret_cast<const void*>(&helper_poisson_exp),
             mj::sig_of(&helper_poisson_exp), {ths}, true);
  const mj::Value yds =
      b.i32_to_f64(b.load_idx(mj::Type::I32, y, ti, 2, tag_y));
  b.store_idx(b.sub(b.mul(yds, ths), es), lp, ti, 3, tag_lp);
  b.store_idx(b.sub(yds, es), d, ti, 3, tag_d);
  b.br(thdr, {b.add(ti, b.ci64(1))});

  b.set_block(done);
  b.ret();
  return mj::compile(fn, target, code, err);
}

// --- 8. normal_id_block (scalar sigma, exact bit-for-bit) ------------------

bool build_normal_block(const mj::Target& target, mj::Code& code,
                        std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::F64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I64},
                    0b0110111};
  mj::Builder b(fn, lanes, sig);

  const mj::Value y = b.arg(0);
  const mj::Value eta = b.arg(1);
  const mj::Value al = b.arg(2);
  const mj::Value inv_s = b.arg(3);
  const mj::Value lp = b.arg(4);
  const mj::Value d = b.arg(5);
  const mj::Value m = b.arg(6);

  const mj::MemTag tag_y{1, true, false};
  const mj::MemTag tag_eta{2, true, false};
  const mj::MemTag tag_al{3, true, false};
  const mj::MemTag tag_lp{4, false, false};
  const mj::MemTag tag_d{5, false, false};

  const mj::Value inv_sv = b.splat(inv_s);

  const mj::Block vhdr = b.block({mj::Type::I64});
  const mj::Block vbody = b.block();
  const mj::Block thdr = b.block({mj::Type::I64});
  const mj::Block tbody = b.block();
  const mj::Block done = b.block();

  b.br(vhdr, {b.ci64(0)});

  b.set_block(vhdr);
  const mj::Value i = b.param(vhdr, 0);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i, b.ci64(lanes)), m), vbody, {}, thdr,
            {i});

  b.set_block(vbody);
  const mj::Value off = b.shl(i, b.ci64(3));
  const mj::Value yv = b.load(mj::Type::F64V, b.add(y, off), 0, tag_y);
  const mj::Value ev = b.load(mj::Type::F64V, b.add(eta, off), 0, tag_eta);
  const mj::Value av = b.load(mj::Type::F64V, b.add(al, off), 0, tag_al);
  const mj::Value ys = b.mul(b.sub(b.sub(yv, ev), av), inv_sv);
  b.store(b.mul(ys, ys), b.add(lp, off), 0, tag_lp);
  b.store(b.mul(inv_sv, ys), b.add(d, off), 0, tag_d);
  b.br(vhdr, {b.add(i, b.ci64(lanes))});

  b.set_block(thdr);
  const mj::Value ti = b.param(thdr, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, ti, m), tbody, {}, done, {});

  b.set_block(tbody);
  const mj::Value yst =
      b.mul(b.sub(b.sub(b.load_idx(mj::Type::F64, y, ti, 3, tag_y),
                        b.load_idx(mj::Type::F64, eta, ti, 3, tag_eta)),
                  b.load_idx(mj::Type::F64, al, ti, 3, tag_al)),
            inv_s);
  b.store_idx(b.mul(yst, yst), lp, ti, 3, tag_lp);
  b.store_idx(b.mul(inv_s, yst), d, ti, 3, tag_d);
  b.br(thdr, {b.add(ti, b.ci64(1))});

  b.set_block(done);
  b.ret();
  return mj::compile(fn, target, code, err);
}

// --- Fork-safe single-compilation atomic cache -----------------------------

const CacheEntry* get_cache() noexcept {
  return g_cache.get_or_init([](uint64_t epoch, CacheEntry& entry) -> bool {
    if (jit_disabled_by_env(epoch)) return false;
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;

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
    if (jit_disabled_by_env(epoch)) return false;
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;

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

bool backend_compiled() noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  return true;
#else
  return false;
#endif
}

bool active() noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  return get_cache() != nullptr;
#else
  return false;
#endif
}

Info info() noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  const CacheEntry* c = get_cache();
  if (c != nullptr) return c->info;
#endif
  return Info{};
}

bool short_lse_rows(const double* x, int64_t rs, int64_t K, int64_t R,
                    double* out) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (R <= 0) return true;
  if (K < 2 || K > 8) return false;
  const LseKEntry* e = get_lse_k(static_cast<int>(K));
  if (!e) return false;
  mj::call_entry(e->fwd, x, rs * 8, R, out, block_math::kExpTab);
  return true;
#else
  (void)x;
  (void)rs;
  (void)K;
  (void)R;
  (void)out;
  return false;
#endif
}

bool short_lse_rows_pullback(const double* x, int64_t rs, int64_t K, int64_t R,
                             const double* y, const double* t,
                             double* c) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (R <= 0) return true;
  if (K < 2 || K > 8) return false;
  const LseKEntry* e = get_lse_k(static_cast<int>(K));
  if (!e) return false;
  mj::call_entry(e->bwd, x, rs * 8, R, y, t, c, block_math::kExpTab);
  return true;
#else
  (void)x;
  (void)rs;
  (void)K;
  (void)R;
  (void)y;
  (void)t;
  (void)c;
  return false;
#endif
}

bool glm_block_eta(const double* X_col, int64_t ldX, int64_t K, int64_t m,
                   const double* beta, double* eta) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (m <= 0 || K <= 0) return true;
  const CacheEntry* c = get_cache();
  if (!c) return false;
  mj::call_entry(c->glm_eta, X_col, ldX * 8, K, m, beta, eta);
  return true;
#else
  (void)X_col;
  (void)ldX;
  (void)K;
  (void)m;
  (void)beta;
  (void)eta;
  return false;
#endif
}

bool bernoulli_logit_block(const double* yt, const double* sign, double* lp,
                           double* d, int64_t m, const double* const* x_cols,
                           int64_t n_cols, int do_sums, double* lps4,
                           double* ds4, double* cols_pair2,
                           int* did_sums) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (n_cols < 0 || n_cols > 8) return false;
  if (m <= 0) {
    if (did_sums) *did_sums = do_sums ? 1 : 0;
    return true;
  }
  const CacheEntry* c = get_cache();
  if (!c) return false;
  const int ds = mj::call_entry(c->bern[n_cols], yt, sign, lp, d, m, x_cols,
                                do_sums, lps4, ds4, cols_pair2);
  if (did_sums) *did_sums = ds;
  return true;
#else
  (void)yt;
  (void)sign;
  (void)lp;
  (void)d;
  (void)m;
  (void)x_cols;
  (void)n_cols;
  (void)do_sums;
  (void)lps4;
  (void)ds4;
  (void)cols_pair2;
  (void)did_sums;
  return false;
#endif
}

bool bernoulli_logit_block_k1(const double* yt, const double* sign, double* lp,
                              double* d, int64_t m, const double* x0,
                              int64_t inner8_end, int do_sums, double* lps4,
                              double* ds4, double* p8, int* did_sums) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (m <= 0) {
    if (did_sums) *did_sums = do_sums ? 1 : 0;
    return true;
  }
  const CacheEntry* c = get_cache();
  if (!c) return false;
  const int ds = mj::call_entry(c->bern_k1, yt, sign, lp, d, m, x0, inner8_end,
                                do_sums, lps4, ds4, p8);
  if (did_sums) *did_sums = ds;
  return true;
#else
  (void)yt;
  (void)sign;
  (void)lp;
  (void)d;
  (void)m;
  (void)x0;
  (void)inner8_end;
  (void)do_sums;
  (void)lps4;
  (void)ds4;
  (void)p8;
  (void)did_sums;
  return false;
#endif
}

bool poisson_log_block(const double* eta, const double* al, const int32_t* y,
                       double* lp, double* d, int64_t m) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (m <= 0) return true;
  const CacheEntry* c = get_cache();
  if (!c) return false;
  mj::call_entry(c->pois, eta, al, y, lp, d, m, block_math::kExpTab);
  return true;
#else
  (void)eta;
  (void)al;
  (void)y;
  (void)lp;
  (void)d;
  (void)m;
  return false;
#endif
}

bool normal_id_block(const double* y, const double* eta, const double* al,
                     double inv_sigma, double* lp, double* d,
                     int64_t m) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (m <= 0) return true;
  const CacheEntry* c = get_cache();
  if (!c) return false;
  mj::call_entry(c->norm, y, eta, al, inv_sigma, lp, d, m);
  return true;
#else
  (void)y;
  (void)eta;
  (void)al;
  (void)inv_sigma;
  (void)lp;
  (void)d;
  (void)m;
  return false;
#endif
}

}  // namespace jit_fused
}  // namespace stanli
