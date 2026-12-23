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
using BernoulliK1FusedFn = int (*)(const int32_t* y, const double* x0,
                                   double beta0, const double* base,
                                   int64_t base_step, double* lp, double* d,
                                   int64_t m, int64_t inner8_end, int flags,
                                   double* lps4, double* ds4, double* p8);
using BernoulliBlockFusedFn = int (*)(const int32_t* y,
                                      const double* const* x_cols,
                                      const double* beta, const double* base,
                                      int64_t base_step, double* lp, double* d,
                                      int64_t m, int flags, double* lps4,
                                      double* ds4, double* cols_pair2);
using PoissonBlockFn = void (*)(const double* eta, const double* al,
                                const int32_t* y, double* lp, double* d,
                                int64_t m, const block_math::ExpTabEntry* tab);
using NormalBlockFn = void (*)(const double* y, const double* eta,
                               const double* al, double inv_sigma, double* lp,
                               double* d, int64_t m);

struct CacheEntry {
  mj::OwnedExecSlab slab{};
  GlmEtaFn glm_eta = nullptr;
  BernoulliBlockFn bern[5]{};
  BernoulliK1Fn bern_k1 = nullptr;
  BernoulliK1FusedFn bern_k1_fused = nullptr;
  BernoulliBlockFusedFn bern_fused[5]{};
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
// Delegates to canonical veclift::math::MathEmitter.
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
                             mj::MemTag tag_yt, mj::MemTag tag_d) {
  constexpr double kCutoff = 20.0;
  const mj::Value cut_v = b.splat(b.cf64(kCutoff));
  const mj::Value all_ones_mv = b.bitcast(b.splat(b.ci64(-1)), mj::Type::MV);
  const mj::Value zero_mv = b.bitcast(b.splat(b.ci64(0)), mj::Type::MV);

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
  const mj::Value uv0 = emit_exp_normal(b, b.neg(ac0), use_fma);
  const mj::Value uv1 = emit_exp_normal(b, b.neg(ac1), use_fma);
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
  b.store(emit_exp_normal(b, b.neg(ac), use_fma), b.add(d, eoff), 0, tag_d);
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
  const mj::Value us = emit_exp_normal(b, b.splat(b.neg(acs)), use_fma);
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
  mj::Value x_ptr[4];
  for (int c = 0; c < n_cols; ++c)
    x_ptr[c] = b.load(mj::Type::I64, x_cols, c * 8, tag_x);

  const mj::Value any_outside =
      emit_bern_exp_pass(b, lanes, use_fma, yt, d, m, tag_yt, tag_d);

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
  // For lanes == 4 (AVX2), keep Pair2 accumulators as two scalar F64 params
  // per column so we preserve the reference's sequential even/odd association.
  const int n_col_params = (lanes == 4) ? 2 * n_cols : n_cols;
  for (int r = 0; r < n_col_params; ++r)
    sum_params.push_back((lanes == 4) ? mj::Type::F64 : mj::Type::F64V);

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
    for (int c = 0; c < n_cols; ++c) {
      init_args.push_back(b.load(mj::Type::F64, cols_p, c * 16, tag_sum));
      init_args.push_back(b.load(mj::Type::F64, cols_p, c * 16 + 8, tag_sum));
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
      const mj::Value dv0 = b.extract(dv, 0);
      const mj::Value dv1 = b.extract(dv, 1);
      const mj::Value dv2 = b.extract(dv, 2);
      const mj::Value dv3 = b.extract(dv, 3);
      for (int c = 0; c < n_cols; ++c) {
        const mj::Value xp = b.add(x_ptr[c], soff);
        const mj::Value x0 = b.load(mj::Type::F64, xp, 0, tag_x);
        const mj::Value x1 = b.load(mj::Type::F64, xp, 8, tag_x);
        const mj::Value x2 = b.load(mj::Type::F64, xp, 16, tag_x);
        const mj::Value x3 = b.load(mj::Type::F64, xp, 24, tag_x);
        mj::Value a0 = s_cur[3 + 2 * c];
        mj::Value a1 = s_cur[3 + 2 * c + 1];
        a0 = emit_madd(b, use_fma, x0, dv0, a0);
        a1 = emit_madd(b, use_fma, x1, dv1, a1);
        a0 = emit_madd(b, use_fma, x2, dv2, a0);
        a1 = emit_madd(b, use_fma, x3, dv3, a1);
        s_next[3 + 2 * c] = a0;
        s_next[3 + 2 * c + 1] = a1;
      }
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
    for (int j = 0; j < 2; ++j) {
      const int32_t disp = j * 8;
      mj::Value lv, dv;
      emit_bern_lp_d_vec(
          b, b.splat(b.load(mj::Type::F64, b.add(yt, spoff), disp, tag_yt)),
          b.splat(b.load(mj::Type::F64, b.add(d, spoff), disp, tag_d)),
          b.splat(b.load(mj::Type::F64, b.add(sign, spoff), disp, tag_sg)),
          use_fma, lv, dv);
      const mj::Value ls = b.extract(lv, 0);
      const mj::Value ds = b.extract(dv, 0);
      b.store(ls, b.add(lp, spoff), disp, tag_lp);
      b.store(ds, b.add(d, spoff), disp, tag_d);
      for (int c = 0; c < n_cols; ++c) {
        const mj::Value xs =
            b.load(mj::Type::F64, b.add(x_ptr[c], spoff), disp, tag_x);
        sp_next[3 + 2 * c + j] =
            emit_madd(b, use_fma, xs, ds, sp_next[3 + 2 * c + j]);
      }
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
    for (int c = 0; c < n_cols; ++c) {
      b.store(b.param(sum_store, 3 + 2 * c), cols_p, c * 16, tag_sum);
      b.store(b.param(sum_store, 3 + 2 * c + 1), cols_p, c * 16 + 8, tag_sum);
    }
  } else {
    b.store(b.param(sum_store, 1), lps4, 0, tag_sum);
    b.store(b.param(sum_store, 2), lps4, 16, tag_sum);
    b.store(b.param(sum_store, 3), ds4, 0, tag_sum);
    b.store(b.param(sum_store, 4), ds4, 16, tag_sum);
    for (int c = 0; c < n_cols; ++c)
      b.store(b.param(sum_store, 5 + c), cols_p, c * 16, tag_sum);
  }
  b.br(sum_tail, {sti});

  emit_bern_tail_loop(b, use_fma, sum_tail, yt, sign, lp, d, m, tag_yt, tag_sg,
                      tag_lp, tag_d);
  return mj::compile(fn, target, code, err);
}

// --- 6. bernoulli_logit_block_k1 (K=1 with fused Redux4 + Inner8) ----------

bool build_bernoulli_k1(const mj::Target& target, mj::Code& code,
                        std::string* err) {
  const int lanes = target.f64_lanes();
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
      emit_bern_exp_pass(b, lanes, use_fma, yt, d, m, tag_yt, tag_d);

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

// --- 6b. Fused 1-pass Bernoulli-logit helpers (sign, eta, exp, lp_d, sums) -

mj::Value emit_load_sign_vec(mj::Builder& b, int lanes, mj::Value y_ptr,
                             mj::Value row_idx, mj::MemTag tag_y) {
  const mj::Value yoff = b.shl(row_idx, b.ci64(2));
  const mj::Value yp = b.add(y_ptr, yoff);
  mj::Value yv = b.splat(b.cf64(0.0));
  for (int l = 0; l < lanes; ++l) {
    const mj::Value ys = b.i32_to_f64(b.load(mj::Type::I32, yp, l * 4, tag_y));
    yv = (l == 0) ? b.splat(ys) : b.insert(yv, ys, l);
  }
  return b.sub(b.mul(b.splat(b.cf64(2.0)), yv), b.splat(b.cf64(1.0)));
}

mj::Value emit_load_base_vec(mj::Builder& b, int lanes, mj::Value base_ptr,
                             mj::Value base_step, mj::Value row_idx,
                             mj::Value base_scalar_v, mj::MemTag tag_base) {
  // base_step is 0 (scalar broadcast) or 1 (vector load).
  const mj::Block v_ld = b.block();
  const mj::Block s_ld = b.block();
  const mj::Block done = b.block({mj::Type::F64V});
  b.br_cond(b.cmp(mj::Cond::Ne, base_step, b.ci64(0)), v_ld, {}, s_ld, {});
  b.set_block(v_ld);
  b.br(done, {b.load(mj::Type::F64V, b.add(base_ptr, b.shl(row_idx, b.ci64(3))),
                     0, tag_base)});
  b.set_block(s_ld);
  b.br(done, {base_scalar_v});
  b.set_block(done);
  return b.param(done, 0);
}

void emit_bern_fused_elem_vec(mj::Builder& b, bool use_fma, mj::Value eta,
                              mj::Value al, mj::Value sg, mj::Value cut_v,
                              mj::Value all_ones_mv, mj::Value& bad_mv,
                              mj::Value& lv, mj::Value& dv) {
  const mj::Value yt = b.mul(sg, b.add(eta, al));
  const mj::Value av = b.abs(yt);
  const mj::Value in = b.cmp(mj::Cond::Le, av, cut_v);  // false for NaN
  const mj::Value ac = b.vselect(in, av, cut_v);
  const mj::Value uv = emit_exp_normal(b, b.neg(ac), use_fma);
  bad_mv = b.bor(bad_mv, b.bxor(in, all_ones_mv));
  emit_bern_lp_d_vec(b, yt, uv, sg, use_fma, lv, dv);
}

bool build_bernoulli_k1_fused(const mj::Target& target, mj::Code& code,
                              std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = target.has_fma;
  constexpr double kCutoff = 20.0;

  mj::Function fn;
  // (y, x0, beta0, base, base_step, lp, d, m, inner8_end, flags, lps4, ds4, p8)
  // flags bit 0: do_sums, bit 1: write_out.
  const mj::Sig sig{mj::Type::I32,
                    {mj::Type::I64, mj::Type::I64, mj::Type::F64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I32, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64},
                    0b1110001101011};
  mj::Builder b(fn, lanes, sig);

  const mj::Value y_ptr = b.arg(0);
  const mj::Value x0 = b.arg(1);
  const mj::Value beta0_s = b.arg(2);
  const mj::Value base_ptr = b.arg(3);
  const mj::Value base_step = b.arg(4);
  const mj::Value lp = b.arg(5);
  const mj::Value d = b.arg(6);
  const mj::Value m = b.arg(7);
  const mj::Value inner8_end = b.arg(8);
  const mj::Value flags = b.arg(9);
  const mj::Value lps4 = b.arg(10);
  const mj::Value ds4 = b.arg(11);
  const mj::Value p8 = b.arg(12);

  const mj::MemTag tag_y{1, true, false};
  const mj::MemTag tag_x{2, true, false};
  const mj::MemTag tag_base{3, true, false};
  const mj::MemTag tag_lp{4, false, false};
  const mj::MemTag tag_d{5, false, false};
  const mj::MemTag tag_sum{6, false, false};

  const mj::Value do_sums =
      b.cmp(mj::Cond::Ne, b.band(flags, b.ci32(1)), b.ci32(0));
  const mj::Value write_out =
      b.cmp(mj::Cond::Ne, b.band(flags, b.ci32(2)), b.ci32(0));
  const mj::Block ret_zero_blk = b.block();
  const mj::Block go = b.block();
  b.br_cond(do_sums, go, {}, ret_zero_blk, {});

  b.set_block(ret_zero_blk);
  b.ret(b.ci32(0));

  b.set_block(go);
  const mj::Value cut_v = b.splat(b.cf64(kCutoff));
  const mj::Value all_ones_mv = b.bitcast(b.splat(b.ci64(-1)), mj::Type::MV);
  const mj::Value zero_mv = b.bitcast(b.splat(b.ci64(0)), mj::Type::MV);
  const mj::Value b0_v = b.splat(beta0_s);
  const mj::Value is_vec_base = b.cmp(mj::Cond::Ne, base_step, b.ci64(0));
  const mj::Value base_scalar_v =
      b.splat(b.load(mj::Type::F64, base_ptr, 0, tag_base));

  const int n_acc = (lanes == 4) ? 4 : 8;  // lps, ds, p8
  std::vector<mj::Type> s_types;
  s_types.push_back(mj::Type::I64);  // i
  s_types.push_back(mj::Type::MV);   // bad
  for (int i = 0; i < n_acc; ++i) s_types.push_back(mj::Type::F64V);

  const mj::Block s8_hdr = b.block(s_types);
  const mj::Block s8_body = b.block();
  const mj::Block s4_hdr = b.block(s_types);
  const mj::Block s4_body = b.block();
  const mj::Block chk = b.block(s_types);
  const mj::Block t_hdr = b.block({mj::Type::I64, mj::Type::I32});
  const mj::Block t_body = b.block();
  const mj::Block t_store = b.block();
  const mj::Block t_next = b.block();
  const mj::Block commit_blk = b.block();
  const mj::Block s_ok = b.block(s_types);

  std::vector<mj::Value> init;
  init.push_back(b.ci64(0));
  init.push_back(zero_mv);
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

  // 8-row loop: Redux4 + Inner8
  b.set_block(s8_hdr);
  std::vector<mj::Value> cur(s_types.size());
  for (size_t k = 0; k < s_types.size(); ++k)
    cur[k] = b.param(s8_hdr, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Le, b.add(cur[0], b.ci64(8)), inner8_end), s8_body,
            {}, s4_hdr, cur);

  b.set_block(s8_body);
  std::vector<mj::Value> nxt = cur;
  const mj::Value i8 = cur[0];
  mj::Value bad8 = cur[1];
  nxt[0] = b.add(i8, b.ci64(8));
  const mj::Value off8 = b.shl(i8, b.ci64(3));
  const int n_vecs = (lanes == 4) ? 2 : 4;
  mj::Value lv[4], dv[4], xv[4];
  for (int q = 0; q < n_vecs; ++q) {
    const int32_t disp = q * lanes * 8;
    const mj::Value row = b.add(i8, b.ci64(q * lanes));
    xv[q] = b.load(mj::Type::F64V, b.add(x0, off8), disp, tag_x);
    const mj::Value alv = emit_load_base_vec(b, lanes, base_ptr, base_step, row,
                                             base_scalar_v, tag_base);
    const mj::Value sgv = emit_load_sign_vec(b, lanes, y_ptr, row, tag_y);
    emit_bern_fused_elem_vec(b, use_fma, b.mul(xv[q], b0_v), alv, sgv, cut_v,
                             all_ones_mv, bad8, lv[q], dv[q]);
  }
  const mj::Block s8_st = b.block();
  const mj::Block s8_acc = b.block();
  b.br_cond(write_out, s8_st, {}, s8_acc, {});
  b.set_block(s8_st);
  for (int q = 0; q < n_vecs; ++q) {
    const int32_t disp = q * lanes * 8;
    b.store(lv[q], b.add(lp, off8), disp, tag_lp);
    b.store(dv[q], b.add(d, off8), disp, tag_d);
  }
  b.br(s8_acc, {});
  b.set_block(s8_acc);
  nxt[1] = bad8;
  if (lanes == 4) {
    nxt[2] = b.add(b.add(cur[2], lv[0]), lv[1]);
    nxt[3] = b.add(b.add(cur[3], dv[0]), dv[1]);
    nxt[4] = emit_madd(b, use_fma, xv[0], dv[0], cur[4]);
    nxt[5] = emit_madd(b, use_fma, xv[1], dv[1], cur[5]);
  } else {
    nxt[2] = b.add(b.add(cur[2], lv[0]), lv[2]);
    nxt[3] = b.add(b.add(cur[3], lv[1]), lv[3]);
    nxt[4] = b.add(b.add(cur[4], dv[0]), dv[2]);
    nxt[5] = b.add(b.add(cur[5], dv[1]), dv[3]);
    for (int q = 0; q < 4; ++q)
      nxt[6 + q] = emit_madd(b, use_fma, xv[q], dv[q], cur[6 + q]);
  }
  b.br(s8_hdr, nxt);

  // Remaining full groups of 4 rows: Redux4 only
  b.set_block(s4_hdr);
  std::vector<mj::Value> c4(s_types.size());
  for (size_t k = 0; k < s_types.size(); ++k)
    c4[k] = b.param(s4_hdr, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Le, b.add(c4[0], b.ci64(4)), m), s4_body, {}, chk,
            c4);

  b.set_block(s4_body);
  std::vector<mj::Value> n4 = c4;
  const mj::Value i4 = c4[0];
  mj::Value bad4 = c4[1];
  n4[0] = b.add(i4, b.ci64(4));
  const mj::Value off4 = b.shl(i4, b.ci64(3));
  const int n4v = (lanes == 4) ? 1 : 2;
  mj::Value l4[2], d4[2];
  for (int q = 0; q < n4v; ++q) {
    const int32_t disp = q * lanes * 8;
    const mj::Value row = b.add(i4, b.ci64(q * lanes));
    const mj::Value xq = b.load(mj::Type::F64V, b.add(x0, off4), disp, tag_x);
    const mj::Value alv = emit_load_base_vec(b, lanes, base_ptr, base_step, row,
                                             base_scalar_v, tag_base);
    const mj::Value sgv = emit_load_sign_vec(b, lanes, y_ptr, row, tag_y);
    emit_bern_fused_elem_vec(b, use_fma, b.mul(xq, b0_v), alv, sgv, cut_v,
                             all_ones_mv, bad4, l4[q], d4[q]);
  }
  const mj::Block s4_st = b.block();
  const mj::Block s4_acc = b.block();
  b.br_cond(write_out, s4_st, {}, s4_acc, {});
  b.set_block(s4_st);
  for (int q = 0; q < n4v; ++q) {
    const int32_t disp = q * lanes * 8;
    b.store(l4[q], b.add(lp, off4), disp, tag_lp);
    b.store(d4[q], b.add(d, off4), disp, tag_d);
  }
  b.br(s4_acc, {});
  b.set_block(s4_acc);
  n4[1] = bad4;
  if (lanes == 4) {
    n4[2] = b.add(c4[2], l4[0]);
    n4[3] = b.add(c4[3], d4[0]);
  } else {
    n4[2] = b.add(c4[2], l4[0]);
    n4[3] = b.add(c4[3], l4[1]);
    n4[4] = b.add(c4[4], d4[0]);
    n4[5] = b.add(c4[5], d4[1]);
  }
  b.br(s4_hdr, n4);

  // Check vector bad mask before tail loop.
  b.set_block(chk);
  std::vector<mj::Value> ck(s_types.size());
  for (size_t k = 0; k < s_types.size(); ++k)
    ck[k] = b.param(chk, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Ne, b.any(ck[1]), b.ci32(0)), ret_zero_blk, {},
            t_hdr, {ck[0], b.ci32(0)});

  // Scalar tail (0..3 rows)
  b.set_block(t_hdr);
  const mj::Value ti = b.param(t_hdr, 0);
  const mj::Value tbad = b.param(t_hdr, 1);
  b.br_cond(b.cmp(mj::Cond::Lt, ti, m), t_body, {}, commit_blk, {});

  b.set_block(t_body);
  const mj::Value xts = b.load_idx(mj::Type::F64, x0, ti, 3, tag_x);
  const mj::Value als =
      b.load_idx(mj::Type::F64, base_ptr, b.select(is_vec_base, ti, b.ci64(0)),
                 3, tag_base);
  const mj::Value yts_i =
      b.i32_to_f64(b.load_idx(mj::Type::I32, y_ptr, ti, 2, tag_y));
  const mj::Value sgs = b.sub(b.mul(b.cf64(2.0), yts_i), b.cf64(1.0));
  const mj::Value yts = b.mul(sgs, b.add(b.mul(xts, beta0_s), als));
  const mj::Value avs = b.abs(yts);
  const mj::Value ins = b.cmp(mj::Cond::Le, avs, b.cf64(kCutoff));
  b.br_cond(ins, t_store, {}, ret_zero_blk, {});

  b.set_block(t_store);
  const mj::Value uvs = emit_exp_normal(b, b.splat(b.neg(avs)), use_fma);
  mj::Value ltv, dtv;
  emit_bern_lp_d_vec(b, b.splat(yts), uvs, b.splat(sgs), use_fma, ltv, dtv);
  const mj::Block t_w = b.block();
  b.br_cond(write_out, t_w, {}, t_next, {});
  b.set_block(t_w);
  b.store_idx(b.extract(ltv, 0), lp, ti, 3, tag_lp);
  b.store_idx(b.extract(dtv, 0), d, ti, 3, tag_d);
  b.br(t_next, {});
  b.set_block(t_next);
  b.br(t_hdr, {b.add(ti, b.ci64(1)), tbad});

  b.set_block(commit_blk);
  b.br(s_ok, ck);
  b.set_block(s_ok);
  if (lanes == 4) {
    b.store(ck[2], lps4, 0, tag_sum);
    b.store(ck[3], ds4, 0, tag_sum);
    b.store(ck[4], p8, 0, tag_sum);
    b.store(ck[5], p8, 32, tag_sum);
  } else {
    b.store(ck[2], lps4, 0, tag_sum);
    b.store(ck[3], lps4, 16, tag_sum);
    b.store(ck[4], ds4, 0, tag_sum);
    b.store(ck[5], ds4, 16, tag_sum);
    for (int q = 0; q < 4; ++q) b.store(ck[6 + q], p8, q * 16, tag_sum);
  }
  b.ret(b.ci32(1));
  return mj::compile(fn, target, code, err);
}

bool build_bernoulli_block_fused(const mj::Target& target, int n_cols,
                                 mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  const bool use_fma = target.has_fma;
  constexpr double kCutoff = 20.0;

  mj::Function fn;
  // (y, x_cols, beta, base, base_step, lp, d, m, flags, lps4, ds4, cols_p)
  const mj::Sig sig{
      mj::Type::I32,
      {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
       mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
       mj::Type::I32, mj::Type::I64, mj::Type::I64, mj::Type::I64},
      0b111001101111};
  mj::Builder b(fn, lanes, sig);

  const mj::Value y_ptr = b.arg(0);
  const mj::Value x_cols = b.arg(1);
  const mj::Value beta = b.arg(2);
  const mj::Value base_ptr = b.arg(3);
  const mj::Value base_step = b.arg(4);
  const mj::Value lp = b.arg(5);
  const mj::Value d = b.arg(6);
  const mj::Value m = b.arg(7);
  const mj::Value flags = b.arg(8);
  const mj::Value lps4 = b.arg(9);
  const mj::Value ds4 = b.arg(10);
  const mj::Value cols_p = b.arg(11);

  const mj::MemTag tag_y{1, true, false};
  const mj::MemTag tag_x{2, true, false};
  const mj::MemTag tag_b{3, true, false};
  const mj::MemTag tag_base{4, true, false};
  const mj::MemTag tag_lp{5, false, false};
  const mj::MemTag tag_d{6, false, false};
  const mj::MemTag tag_sum{7, false, false};

  const mj::Value do_sums =
      b.cmp(mj::Cond::Ne, b.band(flags, b.ci32(1)), b.ci32(0));
  const mj::Value write_out =
      b.cmp(mj::Cond::Ne, b.band(flags, b.ci32(2)), b.ci32(0));
  const mj::Block ret_zero_blk = b.block();
  const mj::Block go = b.block();
  b.br_cond(do_sums, go, {}, ret_zero_blk, {});

  b.set_block(ret_zero_blk);
  b.ret(b.ci32(0));

  b.set_block(go);
  const mj::Value cut_v = b.splat(b.cf64(kCutoff));
  const mj::Value all_ones_mv = b.bitcast(b.splat(b.ci64(-1)), mj::Type::MV);
  const mj::Value zero_mv = b.bitcast(b.splat(b.ci64(0)), mj::Type::MV);
  const mj::Value is_vec_base = b.cmp(mj::Cond::Ne, base_step, b.ci64(0));
  const mj::Value base_scalar_v =
      b.splat(b.load(mj::Type::F64, base_ptr, 0, tag_base));

  mj::Value x_ptr[4], beta_s[4], beta_v[4];
  for (int c = 0; c < n_cols; ++c) {
    x_ptr[c] = b.load(mj::Type::I64, x_cols, c * 8, tag_x);
    beta_s[c] = b.load(mj::Type::F64, beta, c * 8, tag_b);
    beta_v[c] = b.splat(beta_s[c]);
  }

  const int n_redux_vecs = (lanes == 4) ? 2 : 4;
  const int n_col_params = (lanes == 4) ? 2 * n_cols : n_cols;
  std::vector<mj::Type> sum_params;
  sum_params.push_back(mj::Type::I64);
  sum_params.push_back(mj::Type::MV);
  for (int r = 0; r < n_redux_vecs; ++r) sum_params.push_back(mj::Type::F64V);
  for (int r = 0; r < n_col_params; ++r)
    sum_params.push_back((lanes == 4) ? mj::Type::F64 : mj::Type::F64V);

  const mj::Block sum_hdr = b.block(sum_params);
  const mj::Block sum_body = b.block();
  const mj::Block sum_pair = b.block(sum_params);
  const mj::Block sum_pair_body = b.block();
  const mj::Block chk = b.block(sum_params);
  const mj::Block t_hdr = b.block({mj::Type::I64});
  const mj::Block t_body = b.block();
  const mj::Block t_store = b.block();
  const mj::Block t_next = b.block();
  const mj::Block s_ok = b.block();

  std::vector<mj::Value> init;
  init.push_back(b.ci64(0));
  init.push_back(zero_mv);
  if (lanes == 4) {
    init.push_back(b.load(mj::Type::F64V, lps4, 0, tag_sum));
    init.push_back(b.load(mj::Type::F64V, ds4, 0, tag_sum));
    for (int c = 0; c < n_cols; ++c) {
      init.push_back(b.load(mj::Type::F64, cols_p, c * 16, tag_sum));
      init.push_back(b.load(mj::Type::F64, cols_p, c * 16 + 8, tag_sum));
    }
  } else {
    init.push_back(b.load(mj::Type::F64V, lps4, 0, tag_sum));
    init.push_back(b.load(mj::Type::F64V, lps4, 16, tag_sum));
    init.push_back(b.load(mj::Type::F64V, ds4, 0, tag_sum));
    init.push_back(b.load(mj::Type::F64V, ds4, 16, tag_sum));
    for (int c = 0; c < n_cols; ++c)
      init.push_back(b.load(mj::Type::F64V, cols_p, c * 16, tag_sum));
  }
  b.br(sum_hdr, init);

  b.set_block(sum_hdr);
  std::vector<mj::Value> cur(sum_params.size());
  for (size_t k = 0; k < sum_params.size(); ++k)
    cur[k] = b.param(sum_hdr, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Le, b.add(cur[0], b.ci64(4)), m), sum_body, {},
            sum_pair, cur);

  b.set_block(sum_body);
  std::vector<mj::Value> nxt = cur;
  const mj::Value si = cur[0];
  mj::Value bad = cur[1];
  nxt[0] = b.add(si, b.ci64(4));
  const mj::Value soff = b.shl(si, b.ci64(3));
  if (lanes == 4) {
    mj::Value xv[4];
    mj::Value eta = b.splat(b.cf64(0.0));
    for (int c = 0; c < n_cols; ++c) {
      xv[c] = b.load(mj::Type::F64V, b.add(x_ptr[c], soff), 0, tag_x);
      eta = (c == 0) ? b.mul(xv[c], beta_v[c])
                     : b.add(eta, b.mul(xv[c], beta_v[c]));
    }
    const mj::Value alv = emit_load_base_vec(b, lanes, base_ptr, base_step, si,
                                             base_scalar_v, tag_base);
    const mj::Value sgv = emit_load_sign_vec(b, lanes, y_ptr, si, tag_y);
    mj::Value lv, dv;
    emit_bern_fused_elem_vec(b, use_fma, eta, alv, sgv, cut_v, all_ones_mv, bad,
                             lv, dv);
    const mj::Block st = b.block(), acc = b.block();
    b.br_cond(write_out, st, {}, acc, {});
    b.set_block(st);
    b.store(lv, b.add(lp, soff), 0, tag_lp);
    b.store(dv, b.add(d, soff), 0, tag_d);
    b.br(acc, {});
    b.set_block(acc);
    nxt[1] = bad;
    nxt[2] = b.add(cur[2], lv);
    nxt[3] = b.add(cur[3], dv);
    const mj::Value d0 = b.extract(dv, 0), d1 = b.extract(dv, 1),
                    d2 = b.extract(dv, 2), d3 = b.extract(dv, 3);
    for (int c = 0; c < n_cols; ++c) {
      mj::Value a0 = cur[4 + 2 * c], a1 = cur[4 + 2 * c + 1];
      a0 = emit_madd(b, use_fma, b.extract(xv[c], 0), d0, a0);
      a1 = emit_madd(b, use_fma, b.extract(xv[c], 1), d1, a1);
      a0 = emit_madd(b, use_fma, b.extract(xv[c], 2), d2, a0);
      a1 = emit_madd(b, use_fma, b.extract(xv[c], 3), d3, a1);
      nxt[4 + 2 * c] = a0;
      nxt[4 + 2 * c + 1] = a1;
    }
  } else {
    mj::Value lv[2], dv[2], xv[4][2];
    for (int q = 0; q < 2; ++q) {
      const int32_t disp = q * 16;
      const mj::Value row = b.add(si, b.ci64(q * 2));
      mj::Value eta = b.splat(b.cf64(0.0));
      for (int c = 0; c < n_cols; ++c) {
        xv[c][q] = b.load(mj::Type::F64V, b.add(x_ptr[c], soff), disp, tag_x);
        eta = (c == 0) ? b.mul(xv[c][q], beta_v[c])
                       : b.add(eta, b.mul(xv[c][q], beta_v[c]));
      }
      const mj::Value alv = emit_load_base_vec(b, lanes, base_ptr, base_step,
                                               row, base_scalar_v, tag_base);
      const mj::Value sgv = emit_load_sign_vec(b, lanes, y_ptr, row, tag_y);
      emit_bern_fused_elem_vec(b, use_fma, eta, alv, sgv, cut_v, all_ones_mv,
                               bad, lv[q], dv[q]);
    }
    const mj::Block st = b.block(), acc = b.block();
    b.br_cond(write_out, st, {}, acc, {});
    b.set_block(st);
    b.store(lv[0], b.add(lp, soff), 0, tag_lp);
    b.store(dv[0], b.add(d, soff), 0, tag_d);
    b.store(lv[1], b.add(lp, soff), 16, tag_lp);
    b.store(dv[1], b.add(d, soff), 16, tag_d);
    b.br(acc, {});
    b.set_block(acc);
    nxt[1] = bad;
    nxt[2] = b.add(cur[2], lv[0]);
    nxt[3] = b.add(cur[3], lv[1]);
    nxt[4] = b.add(cur[4], dv[0]);
    nxt[5] = b.add(cur[5], dv[1]);
    for (int c = 0; c < n_cols; ++c) {
      mj::Value vc = emit_madd(b, use_fma, xv[c][0], dv[0], cur[6 + c]);
      vc = emit_madd(b, use_fma, xv[c][1], dv[1], vc);
      nxt[6 + c] = vc;
    }
  }
  b.br(sum_hdr, nxt);

  // Optional leftover pair (columns only; Redux4 reads tail from lp/d)
  b.set_block(sum_pair);
  std::vector<mj::Value> sp(sum_params.size());
  for (size_t k = 0; k < sum_params.size(); ++k)
    sp[k] = b.param(sum_pair, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Le, b.add(sp[0], b.ci64(2)), m), sum_pair_body, {},
            chk, sp);

  b.set_block(sum_pair_body);
  std::vector<mj::Value> spn = sp;
  const mj::Value spi = sp[0];
  mj::Value spbad = sp[1];
  spn[0] = b.add(spi, b.ci64(2));
  const mj::Value spoff = b.shl(spi, b.ci64(3));
  if (lanes == 4) {
    for (int j = 0; j < 2; ++j) {
      const mj::Value row = b.add(spi, b.ci64(j));
      mj::Value xs[4];
      mj::Value eta = b.cf64(0.0);
      for (int c = 0; c < n_cols; ++c) {
        xs[c] = b.load_idx(mj::Type::F64, x_ptr[c], row, 3, tag_x);
        eta = (c == 0) ? b.mul(xs[c], beta_s[c])
                       : b.add(eta, b.mul(xs[c], beta_s[c]));
      }
      const mj::Value als =
          b.load_idx(mj::Type::F64, base_ptr,
                     b.select(is_vec_base, row, b.ci64(0)), 3, tag_base);
      const mj::Value sgs = b.sub(
          b.mul(b.cf64(2.0),
                b.i32_to_f64(b.load_idx(mj::Type::I32, y_ptr, row, 2, tag_y))),
          b.cf64(1.0));
      mj::Value lv, dv;
      emit_bern_fused_elem_vec(b, use_fma, b.splat(eta), b.splat(als),
                               b.splat(sgs), cut_v, all_ones_mv, spbad, lv, dv);
      const mj::Value ls = b.extract(lv, 0), ds = b.extract(dv, 0);
      const mj::Block st = b.block(), acc = b.block();
      b.br_cond(write_out, st, {}, acc, {});
      b.set_block(st);
      b.store_idx(ls, lp, row, 3, tag_lp);
      b.store_idx(ds, d, row, 3, tag_d);
      b.br(acc, {});
      b.set_block(acc);
      for (int c = 0; c < n_cols; ++c)
        spn[4 + 2 * c + j] =
            emit_madd(b, use_fma, xs[c], ds, spn[4 + 2 * c + j]);
    }
    spn[1] = spbad;
  } else {
    mj::Value xv[4];
    mj::Value eta = b.splat(b.cf64(0.0));
    for (int c = 0; c < n_cols; ++c) {
      xv[c] = b.load(mj::Type::F64V, b.add(x_ptr[c], spoff), 0, tag_x);
      eta = (c == 0) ? b.mul(xv[c], beta_v[c])
                     : b.add(eta, b.mul(xv[c], beta_v[c]));
    }
    const mj::Value alv = emit_load_base_vec(b, lanes, base_ptr, base_step, spi,
                                             base_scalar_v, tag_base);
    const mj::Value sgv = emit_load_sign_vec(b, lanes, y_ptr, spi, tag_y);
    mj::Value lv, dv;
    emit_bern_fused_elem_vec(b, use_fma, eta, alv, sgv, cut_v, all_ones_mv,
                             spbad, lv, dv);
    const mj::Block st = b.block(), acc = b.block();
    b.br_cond(write_out, st, {}, acc, {});
    b.set_block(st);
    b.store(lv, b.add(lp, spoff), 0, tag_lp);
    b.store(dv, b.add(d, spoff), 0, tag_d);
    b.br(acc, {});
    b.set_block(acc);
    spn[1] = spbad;
    for (int c = 0; c < n_cols; ++c)
      spn[6 + c] = emit_madd(b, use_fma, xv[c], dv, sp[6 + c]);
  }
  b.br(chk, spn);

  b.set_block(chk);
  std::vector<mj::Value> ck(sum_params.size());
  for (size_t k = 0; k < sum_params.size(); ++k)
    ck[k] = b.param(chk, static_cast<int>(k));
  b.br_cond(b.cmp(mj::Cond::Ne, b.any(ck[1]), b.ci32(0)), ret_zero_blk, {},
            t_hdr, {ck[0]});

  b.set_block(t_hdr);
  const mj::Value ti = b.param(t_hdr, 0);
  b.br_cond(b.cmp(mj::Cond::Lt, ti, m), t_body, {}, s_ok, {});

  b.set_block(t_body);
  mj::Value eta = b.cf64(0.0);
  for (int c = 0; c < n_cols; ++c) {
    const mj::Value xs = b.load_idx(mj::Type::F64, x_ptr[c], ti, 3, tag_x);
    eta = (c == 0) ? b.mul(xs, beta_s[c]) : b.add(eta, b.mul(xs, beta_s[c]));
  }
  const mj::Value als =
      b.load_idx(mj::Type::F64, base_ptr, b.select(is_vec_base, ti, b.ci64(0)),
                 3, tag_base);
  const mj::Value sgs =
      b.sub(b.mul(b.cf64(2.0),
                  b.i32_to_f64(b.load_idx(mj::Type::I32, y_ptr, ti, 2, tag_y))),
            b.cf64(1.0));
  const mj::Value yts = b.mul(sgs, b.add(eta, als));
  const mj::Value avs = b.abs(yts);
  b.br_cond(b.cmp(mj::Cond::Le, avs, b.cf64(kCutoff)), t_store, {},
            ret_zero_blk, {});

  b.set_block(t_store);
  const mj::Value uvs = emit_exp_normal(b, b.splat(b.neg(avs)), use_fma);
  mj::Value ltv, dtv;
  emit_bern_lp_d_vec(b, b.splat(yts), uvs, b.splat(sgs), use_fma, ltv, dtv);
  const mj::Block t_w = b.block();
  b.br_cond(write_out, t_w, {}, t_next, {});
  b.set_block(t_w);
  b.store_idx(b.extract(ltv, 0), lp, ti, 3, tag_lp);
  b.store_idx(b.extract(dtv, 0), d, ti, 3, tag_d);
  b.br(t_next, {});
  b.set_block(t_next);
  b.br(t_hdr, {b.add(ti, b.ci64(1))});

  b.set_block(s_ok);
  if (lanes == 4) {
    b.store(ck[2], lps4, 0, tag_sum);
    b.store(ck[3], ds4, 0, tag_sum);
    for (int c = 0; c < n_cols; ++c) {
      b.store(ck[4 + 2 * c], cols_p, c * 16, tag_sum);
      b.store(ck[4 + 2 * c + 1], cols_p, c * 16 + 8, tag_sum);
    }
  } else {
    b.store(ck[2], lps4, 0, tag_sum);
    b.store(ck[3], lps4, 16, tag_sum);
    b.store(ck[4], ds4, 0, tag_sum);
    b.store(ck[5], ds4, 16, tag_sum);
    for (int c = 0; c < n_cols; ++c)
      b.store(ck[6 + c], cols_p, c * 16, tag_sum);
  }
  b.ret(b.ci32(1));
  return mj::compile(fn, target, code, err);
}

// --- 7. poisson_log_block --------------------------------------------------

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

  const mj::Block vhdr = b.block({mj::Type::I64});
  const mj::Block vbody = b.block();
  const mj::Block vcold = b.block();
  const mj::Block vstore = b.block({mj::Type::F64V});
  const mj::Block thdr = b.block({mj::Type::I64});
  const mj::Block tbody = b.block();
  const mj::Block done = b.block();

  b.set_cold(vcold);

  b.br(vhdr, {b.ci64(0)});

  b.set_block(vhdr);
  const mj::Value i = b.param(vhdr, 0);
  b.br_cond(b.cmp(mj::Cond::Le, b.add(i, b.ci64(lanes)), m), vbody, {}, thdr,
            {i});

  b.set_block(vbody);
  const mj::Value off8 = b.shl(i, b.ci64(3));
  const mj::Value off4 = b.shl(i, b.ci64(2));
  const mj::Value theta =
      b.add(b.load(mj::Type::F64V, b.add(eta, off8), 0, tag_eta),
            b.load(mj::Type::F64V, b.add(al, off8), 0, tag_al));
  const mj::Value in = b.cmp(mj::Cond::Le, b.abs(theta), c700);
  const mj::Value th_safe = b.vselect(in, theta, zero_v);
  const mj::Value ev = emit_exp_tab(b, target, th_safe, tab, tag_tab, use_fma);
  b.br_cond(b.any(b.bxor(in, all_ones_mv)), vcold, {}, vstore, {ev});

  b.set_block(vcold);
  mj::Value ef = ev;
  for (int l = 0; l < lanes; ++l) {
    const mj::Value th_l = b.extract(theta, l);
    const mj::Value ex_l =
        b.call(reinterpret_cast<const void*>(&helper_poisson_exp),
               mj::sig_of(&helper_poisson_exp), {th_l}, true);
    ef = b.insert(ef, ex_l, l);
  }
  b.br(vstore, {ef});

  b.set_block(vstore);
  const mj::Value e_fin = b.param(vstore, 0);
  mj::Value yv = b.splat(b.cf64(0.0));
  for (int l = 0; l < lanes; ++l) {
    const mj::Value ys =
        b.i32_to_f64(b.load(mj::Type::I32, b.add(y, off4), l * 4, tag_y));
    yv = (l == 0) ? b.splat(ys) : b.insert(yv, ys, l);
  }
  b.store(b.sub(b.mul(yv, theta), e_fin), b.add(lp, off8), 0, tag_lp);
  b.store(b.sub(yv, e_fin), b.add(d, off8), 0, tag_d);
  b.br(vhdr, {b.add(i, b.ci64(lanes))});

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

    mj::Code codes[14];
    std::string err;
    if (!build_glm_eta(target, codes[0], &err) ||
        !build_bernoulli_k1(target, codes[1], &err) ||
        !build_poisson_block(target, codes[2], &err) ||
        !build_normal_block(target, codes[3], &err) ||
        !build_bernoulli_k1_fused(target, codes[9], &err)) {
      return false;
    }
    for (int nc = 0; nc <= 4; ++nc) {
      if (!build_bernoulli_block(target, nc, codes[4 + nc], &err)) return false;
    }
    for (int nc = 1; nc <= 4; ++nc) {
      if (!build_bernoulli_block_fused(target, nc, codes[9 + nc], &err))
        return false;
    }
    if (!entry.slab.install(codes, 14, &err)) return false;

    entry.glm_eta = entry.slab.entry_as<GlmEtaFn>(0);
    entry.bern_k1 = entry.slab.entry_as<BernoulliK1Fn>(1);
    entry.pois = entry.slab.entry_as<PoissonBlockFn>(2);
    entry.norm = entry.slab.entry_as<NormalBlockFn>(3);
    for (int nc = 0; nc <= 4; ++nc)
      entry.bern[nc] = entry.slab.entry_as<BernoulliBlockFn>(4 + nc);
    entry.bern_k1_fused = entry.slab.entry_as<BernoulliK1FusedFn>(9);
    for (int nc = 1; nc <= 4; ++nc)
      entry.bern_fused[nc] = entry.slab.entry_as<BernoulliBlockFusedFn>(9 + nc);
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
  if (n_cols < 0 || n_cols > 4) return false;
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

bool bernoulli_logit_block_k1_fused(const int32_t* y, const double* x0,
                                    double beta0, const double* base,
                                    int64_t base_step, double* lp, double* d,
                                    int64_t m, int64_t inner8_end, int do_sums,
                                    int write_out, double* lps4, double* ds4,
                                    double* p8, int* did_sums) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (m <= 0) {
    if (did_sums) *did_sums = do_sums ? 1 : 0;
    return true;
  }
  const CacheEntry* c = get_cache();
  if (!c) return false;
  const int flags = (do_sums ? 1 : 0) | (write_out ? 2 : 0);
  const int ds = mj::call_entry(c->bern_k1_fused, y, x0, beta0, base, base_step,
                                lp, d, m, inner8_end, flags, lps4, ds4, p8);
  if (did_sums) *did_sums = ds;
  return true;
#else
  (void)y;
  (void)x0;
  (void)beta0;
  (void)base;
  (void)base_step;
  (void)lp;
  (void)d;
  (void)m;
  (void)inner8_end;
  (void)do_sums;
  (void)write_out;
  (void)lps4;
  (void)ds4;
  (void)p8;
  (void)did_sums;
  return false;
#endif
}

bool bernoulli_logit_block_fused(const int32_t* y, const double* const* x_cols,
                                 const double* beta, const double* base,
                                 int64_t base_step, int64_t n_cols, double* lp,
                                 double* d, int64_t m, int do_sums,
                                 int write_out, double* lps4, double* ds4,
                                 double* cols_pair2, int* did_sums) noexcept {
#ifdef STANLI_JIT_FUSED_BACKEND
  if (n_cols < 1 || n_cols > 4) return false;
  if (m <= 0) {
    if (did_sums) *did_sums = do_sums ? 1 : 0;
    return true;
  }
  const CacheEntry* c = get_cache();
  if (!c) return false;
  const int flags = (do_sums ? 1 : 0) | (write_out ? 2 : 0);
  const int ds =
      mj::call_entry(c->bern_fused[n_cols], y, x_cols, beta, base, base_step,
                     lp, d, m, flags, lps4, ds4, cols_pair2);
  if (did_sums) *did_sums = ds;
  return true;
#else
  (void)y;
  (void)x_cols;
  (void)beta;
  (void)base;
  (void)base_step;
  (void)n_cols;
  (void)lp;
  (void)d;
  (void)m;
  (void)do_sums;
  (void)write_out;
  (void)lps4;
  (void)ds4;
  (void)cols_pair2;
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
