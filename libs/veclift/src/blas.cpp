// Process-once veclift-JIT BLIS gebp register micro-kernel and pure-double
// cache-blocked GEMM / SYRK / TRSM / TRMM / SYMM / Cholesky / Householder QR.
//
// Zero external dependencies, zero thread_local
// destructors.
#include "veclift/blas.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "veclift/codegen.hpp"
#include "veclift/ir.hpp"
#include "veclift/target.hpp"

#if !defined(__EMSCRIPTEN__) && !defined(__wasm__) &&                     \
    ((defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
      defined(_M_X64)))
#define VECLIFT_BLAS_BACKEND 1
#include "veclift/cache.hpp"
#include "veclift/exec.hpp"
#endif

namespace veclift {
namespace blas {

namespace {

namespace mj = ::veclift;

// Register micro-kernel tile limits (shared by cross-target compile_info()).
constexpr int64_t kMaxMr = 16;
constexpr int64_t kMaxNr = 6;
constexpr int64_t kNr = 4;

bool build_gebp_kernel(const mj::Target& target, int mr, int nr, bool beta_zero,
                       mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  const int nvec = mr / lanes;
  const int nacc = nvec * nr;

  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64},
                    0b101110};
  mj::Builder b(fn, lanes, sig);

  const mj::Value k_in = b.arg(0);
  const mj::Value a_in = b.arg(1);
  const mj::Value b_in = b.arg(2);
  const mj::Value c_in = b.arg(3);
  const mj::Value ldc_in = b.arg(4);
  const mj::Value ab_ptr = b.arg(5);

  const mj::MemTag tag_a{/*alias=*/1, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_b{/*alias=*/2, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_c{/*alias=*/3, /*readonly=*/false, /*movable=*/false};
  const mj::MemTag tag_ab{/*alias=*/4, /*readonly=*/true, /*movable=*/false};

  auto emit_k_step = [&](mj::Value a_ptr, mj::Value b_ptr, int unroll_idx,
                         std::vector<mj::Value>& acc) {
    const int32_t a_base = unroll_idx * mr * 8;
    const int32_t b_base = unroll_idx * nr * 8;
    mj::Value a_regs[kMaxMr / 2];  // max nvec = 4 (A64 W=2 MR=8)
    for (int v = 0; v < nvec; ++v) {
      a_regs[v] = b.load(mj::Type::F64V, a_ptr, a_base + v * lanes * 8, tag_a);
    }
    for (int j = 0; j < nr; ++j) {
      const mj::Value bs = b.load(mj::Type::F64, b_ptr, b_base + j * 8, tag_b);
      const mj::Value bv = b.splat(bs);
      for (int v = 0; v < nvec; ++v) {
        mj::Value& dst = acc[static_cast<size_t>(j * nvec + v)];
        if (target.has_fma) {
          dst = b.fma(a_regs[v], bv, dst, mj::FmaKind::MulAdd);
        } else {
          dst = b.add(b.mul(a_regs[v], bv), dst);
        }
      }
    }
  };

  std::vector<mj::Type> loop_params;
  loop_params.reserve(3 + static_cast<size_t>(nacc));
  loop_params.push_back(mj::Type::I64);  // k_rem
  loop_params.push_back(mj::Type::I64);  // a_ptr
  loop_params.push_back(mj::Type::I64);  // b_ptr
  for (int i = 0; i < nacc; ++i) loop_params.push_back(mj::Type::F64V);

  std::vector<mj::Type> epi_params(static_cast<size_t>(nacc), mj::Type::F64V);

  const mj::Block pre4 = b.block();
  const mj::Block hdr4 = b.block(loop_params);
  const mj::Block body4 = b.block();
  const mj::Block pre1 = b.block(loop_params);
  const mj::Block hdr1 = b.block(loop_params);
  const mj::Block body1 = b.block();
  const mj::Block epi = b.block(epi_params);

  // Entry: initialize accumulators to 0 and branch to 4x unrolled k-loop.
  std::vector<mj::Value> init_args;
  init_args.reserve(3 + static_cast<size_t>(nacc));
  init_args.push_back(k_in);
  init_args.push_back(a_in);
  init_args.push_back(b_in);
  const mj::Value zero_v = b.splat(b.cf64(0.0));
  for (int i = 0; i < nacc; ++i) init_args.push_back(zero_v);
  b.br(pre4);

  b.set_block(pre4);
  b.br(hdr4, init_args);

  // 4x unrolled k-loop: while (k_rem >= 4)
  b.set_block(hdr4);
  const mj::Value k4 = b.param(hdr4, 0);
  const mj::Value a4 = b.param(hdr4, 1);
  const mj::Value b4 = b.param(hdr4, 2);
  std::vector<mj::Value> acc4(static_cast<size_t>(nacc));
  for (int i = 0; i < nacc; ++i)
    acc4[static_cast<size_t>(i)] = b.param(hdr4, 3 + i);

  std::vector<mj::Value> pass4;
  pass4.reserve(3 + static_cast<size_t>(nacc));
  pass4.push_back(k4);
  pass4.push_back(a4);
  pass4.push_back(b4);
  for (int i = 0; i < nacc; ++i) pass4.push_back(acc4[static_cast<size_t>(i)]);
  b.br_cond(b.cmp(mj::Cond::Ge, k4, b.ci64(4)), body4, {}, pre1, pass4);

  b.set_block(body4);
  for (int u = 0; u < 4; ++u) emit_k_step(a4, b4, u, acc4);
  std::vector<mj::Value> next4;
  next4.reserve(3 + static_cast<size_t>(nacc));
  next4.push_back(b.sub(k4, b.ci64(4)));
  next4.push_back(b.add(a4, b.ci64(4 * mr * 8)));
  next4.push_back(b.add(b4, b.ci64(4 * nr * 8)));
  for (int i = 0; i < nacc; ++i) next4.push_back(acc4[static_cast<size_t>(i)]);
  b.br(hdr4, next4);

  // Pre-header for 1x tail loop
  b.set_block(pre1);
  std::vector<mj::Value> tail_init(3 + static_cast<size_t>(nacc));
  for (size_t i = 0; i < tail_init.size(); ++i)
    tail_init[i] = b.param(pre1, static_cast<int>(i));
  b.br(hdr1, tail_init);

  // 1x tail k-loop: while (k_rem > 0)
  b.set_block(hdr1);
  const mj::Value k1 = b.param(hdr1, 0);
  const mj::Value a1 = b.param(hdr1, 1);
  const mj::Value b1 = b.param(hdr1, 2);
  std::vector<mj::Value> acc1(static_cast<size_t>(nacc));
  for (int i = 0; i < nacc; ++i)
    acc1[static_cast<size_t>(i)] = b.param(hdr1, 3 + i);
  b.br_cond(b.cmp(mj::Cond::Gt, k1, b.ci64(0)), body1, {}, epi, acc1);

  b.set_block(body1);
  emit_k_step(a1, b1, 0, acc1);
  std::vector<mj::Value> next1;
  next1.reserve(3 + static_cast<size_t>(nacc));
  next1.push_back(b.sub(k1, b.ci64(1)));
  next1.push_back(b.add(a1, b.ci64(mr * 8)));
  next1.push_back(b.add(b1, b.ci64(nr * 8)));
  for (int i = 0; i < nacc; ++i) next1.push_back(acc1[static_cast<size_t>(i)]);
  b.br(hdr1, next1);

  // Epilogue: load alpha (and beta) here so they stay dead during the k-loop.
  b.set_block(epi);
  std::vector<mj::Value> acc_f(static_cast<size_t>(nacc));
  for (int i = 0; i < nacc; ++i)
    acc_f[static_cast<size_t>(i)] = b.param(epi, i);
  const mj::Value alpha_v = b.splat(b.load(mj::Type::F64, ab_ptr, 0, tag_ab));
  mj::Value beta_v;
  if (!beta_zero) {
    beta_v = b.splat(b.load(mj::Type::F64, ab_ptr, 8, tag_ab));
  }
  const mj::Value ldc_bytes = b.shl(ldc_in, b.ci64(3));
  mj::Value col_ptr = c_in;
  for (int j = 0; j < nr; ++j) {
    if (j > 0) col_ptr = b.add(col_ptr, ldc_bytes);
    for (int v = 0; v < nvec; ++v) {
      const int32_t disp = v * lanes * 8;
      const mj::Value acc_vj = acc_f[static_cast<size_t>(j * nvec + v)];
      mj::Value res;
      if (beta_zero) {
        res = b.mul(alpha_v, acc_vj);
      } else {
        const mj::Value c_old = b.load(mj::Type::F64V, col_ptr, disp, tag_c);
        const mj::Value scaled_c = b.mul(beta_v, c_old);
        if (target.has_fma) {
          res = b.fma(alpha_v, acc_vj, scaled_c, mj::FmaKind::MulAdd);
        } else {
          res = b.add(b.mul(alpha_v, acc_vj), scaled_c);
        }
      }
      b.store(res, col_ptr, disp, tag_c);
    }
  }
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

void default_tile(const mj::Target& target, int* mr, int* nr) noexcept {
  // On x86-64 AVX-512 (29 allocatable zmm regs, W=8):
  //   MR=16 (2 vecs), NR=6 -> 12 acc + 2 A + 1 B = 15 <= 29
  // On x86-64 (13 allocatable FP/vec regs):
  //   AVX2 (W=4): MR=8 (2 vecs), NR=4 -> 8 acc + 2 A + 1 B = 11 <= 13
  //   SSE2 (W=2): MR=4 (2 vecs), NR=4 -> 8 acc + 2 A + 1 B = 11 <= 13
  // On AArch64 (29 allocatable FP/vec regs):
  //   NEON (W=2): MR=8 (4 vecs), NR=4 -> 16 acc + 4 A + 1 B = 21 <= 29
  if (target.avx512) {
    *mr = 16;
    *nr = 6;
  } else if (target.isa == mj::Isa::A64 || target.f64_lanes() == 4) {
    *mr = 8;
    *nr = static_cast<int>(kNr);
  } else {
    *mr = 4;
    *nr = static_cast<int>(kNr);
  }
}

// Horizontal sum of an F64V value using scalar extracts (works on all ISAs).
mj::Value emit_hsum(mj::Builder& b, int lanes, mj::Value v) {
  mj::Value s = b.extract(v, 0);
  for (int l = 1; l < lanes; ++l) s = b.add(s, b.extract(v, l));
  return s;
}

// 4-column AXPY kernel for GEMV(trans=false):
//   beta_zero=true:  y[i] = alpha * sum_{c=0..3} A[i + c*lda] * x4[c]
//   beta_zero=false: y[i] = beta * y[i] + alpha * sum_{c=0..3} A[i+c*lda]*x4[c]
// Signature: void gemv_n4(int64_t m, const double* a, int64_t lda,
//                         const double* x4, double* y, const double* ab)
bool build_gemv_n4_kernel(const mj::Target& target, bool beta_zero,
                          mj::Code& code, std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64, mj::Type::I64},
                    0b111010};
  mj::Builder b(fn, lanes, sig);

  const mj::Value m_in = b.arg(0);
  const mj::Value a0_in = b.arg(1);
  const mj::Value lda_in = b.arg(2);
  const mj::Value x_in = b.arg(3);
  const mj::Value y_in = b.arg(4);
  const mj::Value ab_in = b.arg(5);

  const mj::MemTag tag_a{/*alias=*/1, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_x{/*alias=*/2, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_y{/*alias=*/3, /*readonly=*/false, /*movable=*/false};
  const mj::MemTag tag_ab{/*alias=*/4, /*readonly=*/true, /*movable=*/false};

  const mj::Value lda_b = b.shl(lda_in, b.ci64(3));
  const mj::Value a1_in = b.add(a0_in, lda_b);
  const mj::Value a2_in = b.add(a1_in, lda_b);
  const mj::Value a3_in = b.add(a2_in, lda_b);

  const mj::Value x0_s = b.load(mj::Type::F64, x_in, 0, tag_x);
  const mj::Value x1_s = b.load(mj::Type::F64, x_in, 8, tag_x);
  const mj::Value x2_s = b.load(mj::Type::F64, x_in, 16, tag_x);
  const mj::Value x3_s = b.load(mj::Type::F64, x_in, 24, tag_x);
  const mj::Value x0_v = b.splat(x0_s);
  const mj::Value x1_v = b.splat(x1_s);
  const mj::Value x2_v = b.splat(x2_s);
  const mj::Value x3_v = b.splat(x3_s);
  mj::Value beta_s, beta_v;
  if (!beta_zero) {
    beta_s = b.load(mj::Type::F64, ab_in, 8, tag_ab);
    beta_v = b.splat(beta_s);
  }

  auto emit_vec = [&](mj::Value a0p, mj::Value a1p, mj::Value a2p,
                      mj::Value a3p, mj::Value yp, int disp) {
    const mj::Value v0 = b.load(mj::Type::F64V, a0p, disp, tag_a);
    const mj::Value v1 = b.load(mj::Type::F64V, a1p, disp, tag_a);
    const mj::Value v2 = b.load(mj::Type::F64V, a2p, disp, tag_a);
    const mj::Value v3 = b.load(mj::Type::F64V, a3p, disp, tag_a);
    mj::Value acc;
    if (beta_zero) {
      acc = b.mul(x0_v, v0);
    } else {
      const mj::Value yv = b.load(mj::Type::F64V, yp, disp, tag_y);
      acc = b.mul(beta_v, yv);
      acc = target.has_fma ? b.fma(x0_v, v0, acc, mj::FmaKind::MulAdd)
                           : b.add(b.mul(x0_v, v0), acc);
    }
    acc = target.has_fma ? b.fma(x1_v, v1, acc, mj::FmaKind::MulAdd)
                         : b.add(b.mul(x1_v, v1), acc);
    acc = target.has_fma ? b.fma(x2_v, v2, acc, mj::FmaKind::MulAdd)
                         : b.add(b.mul(x2_v, v2), acc);
    acc = target.has_fma ? b.fma(x3_v, v3, acc, mj::FmaKind::MulAdd)
                         : b.add(b.mul(x3_v, v3), acc);
    b.store(acc, yp, disp, tag_y);
  };

  const std::vector<mj::Type> lp = {mj::Type::I64, mj::Type::I64,
                                    mj::Type::I64, mj::Type::I64,
                                    mj::Type::I64, mj::Type::I64};
  const mj::Block pre2 = b.block();
  const mj::Block hdr2 = b.block(lp);
  const mj::Block body2 = b.block();
  const mj::Block pre_v = b.block(lp);
  const mj::Block hdr_v = b.block(lp);
  const mj::Block body_v = b.block();
  const mj::Block pre_s = b.block(lp);
  const mj::Block hdr_s = b.block(lp);
  const mj::Block body_s = b.block();
  const mj::Block done = b.block();

  b.br(pre2);
  b.set_block(pre2);
  b.br(hdr2, {m_in, a0_in, a1_in, a2_in, a3_in, y_in});

  b.set_block(hdr2);
  const mj::Value r2 = b.param(hdr2, 0);
  const mj::Value p2_0 = b.param(hdr2, 1), p2_1 = b.param(hdr2, 2),
                  p2_2 = b.param(hdr2, 3), p2_3 = b.param(hdr2, 4),
                  p2_y = b.param(hdr2, 5);
  const mj::Value step2 = b.ci64(2 * lanes);
  const mj::Value step2_b = b.ci64(2 * lanes * 8);
  b.br_cond(b.cmp(mj::Cond::Ge, r2, step2), body2, {}, pre_v,
            {r2, p2_0, p2_1, p2_2, p2_3, p2_y});

  b.set_block(body2);
  emit_vec(p2_0, p2_1, p2_2, p2_3, p2_y, 0);
  emit_vec(p2_0, p2_1, p2_2, p2_3, p2_y, lanes * 8);
  b.br(hdr2,
       {b.sub(r2, step2), b.add(p2_0, step2_b), b.add(p2_1, step2_b),
        b.add(p2_2, step2_b), b.add(p2_3, step2_b), b.add(p2_y, step2_b)});

  b.set_block(pre_v);
  b.br(hdr_v, {b.param(pre_v, 0), b.param(pre_v, 1), b.param(pre_v, 2),
               b.param(pre_v, 3), b.param(pre_v, 4), b.param(pre_v, 5)});

  b.set_block(hdr_v);
  const mj::Value rv = b.param(hdr_v, 0);
  const mj::Value pv_0 = b.param(hdr_v, 1), pv_1 = b.param(hdr_v, 2),
                  pv_2 = b.param(hdr_v, 3), pv_3 = b.param(hdr_v, 4),
                  pv_y = b.param(hdr_v, 5);
  const mj::Value step_v = b.ci64(lanes);
  const mj::Value step_vb = b.ci64(lanes * 8);
  b.br_cond(b.cmp(mj::Cond::Ge, rv, step_v), body_v, {}, pre_s,
            {rv, pv_0, pv_1, pv_2, pv_3, pv_y});

  b.set_block(body_v);
  emit_vec(pv_0, pv_1, pv_2, pv_3, pv_y, 0);
  b.br(hdr_v,
       {b.sub(rv, step_v), b.add(pv_0, step_vb), b.add(pv_1, step_vb),
        b.add(pv_2, step_vb), b.add(pv_3, step_vb), b.add(pv_y, step_vb)});

  b.set_block(pre_s);
  b.br(hdr_s, {b.param(pre_s, 0), b.param(pre_s, 1), b.param(pre_s, 2),
               b.param(pre_s, 3), b.param(pre_s, 4), b.param(pre_s, 5)});

  b.set_block(hdr_s);
  const mj::Value rs = b.param(hdr_s, 0);
  const mj::Value ps_0 = b.param(hdr_s, 1), ps_1 = b.param(hdr_s, 2),
                  ps_2 = b.param(hdr_s, 3), ps_3 = b.param(hdr_s, 4),
                  ps_y = b.param(hdr_s, 5);
  b.br_cond(b.cmp(mj::Cond::Gt, rs, b.ci64(0)), body_s, {}, done, {});

  b.set_block(body_s);
  const mj::Value s0 = b.load(mj::Type::F64, ps_0, 0, tag_a);
  const mj::Value s1 = b.load(mj::Type::F64, ps_1, 0, tag_a);
  const mj::Value s2 = b.load(mj::Type::F64, ps_2, 0, tag_a);
  const mj::Value s3 = b.load(mj::Type::F64, ps_3, 0, tag_a);
  mj::Value sacc;
  if (beta_zero) {
    sacc = b.mul(x0_s, s0);
  } else {
    const mj::Value ys = b.load(mj::Type::F64, ps_y, 0, tag_y);
    sacc = b.mul(beta_s, ys);
    sacc = target.has_fma ? b.fma(x0_s, s0, sacc, mj::FmaKind::MulAdd)
                          : b.add(b.mul(x0_s, s0), sacc);
  }
  sacc = target.has_fma ? b.fma(x1_s, s1, sacc, mj::FmaKind::MulAdd)
                        : b.add(b.mul(x1_s, s1), sacc);
  sacc = target.has_fma ? b.fma(x2_s, s2, sacc, mj::FmaKind::MulAdd)
                        : b.add(b.mul(x2_s, s2), sacc);
  sacc = target.has_fma ? b.fma(x3_s, s3, sacc, mj::FmaKind::MulAdd)
                        : b.add(b.mul(x3_s, s3), sacc);
  b.store(sacc, ps_y, 0, tag_y);
  b.br(hdr_s, {b.sub(rs, b.ci64(1)), b.add(ps_0, b.ci64(8)),
               b.add(ps_1, b.ci64(8)), b.add(ps_2, b.ci64(8)),
               b.add(ps_3, b.ci64(8)), b.add(ps_y, b.ci64(8))});

  b.set_block(done);
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

// 4-column dot product kernel for GEMV(trans=true):
//   out4[c] = sum_{i=0..m-1} A[i + c*lda] * x[i]   for c = 0..3
// Signature: void gemv_t_dot4(int64_t m, const double* a, int64_t lda,
//                             const double* x, double* out4)
bool build_gemv_t_dot4_kernel(const mj::Target& target, mj::Code& code,
                              std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64},
                    0b11010};
  mj::Builder b(fn, lanes, sig);

  const mj::Value m_in = b.arg(0);
  const mj::Value a0_in = b.arg(1);
  const mj::Value lda_in = b.arg(2);
  const mj::Value x_in = b.arg(3);
  const mj::Value out_in = b.arg(4);

  const mj::MemTag tag_a{/*alias=*/1, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_x{/*alias=*/2, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_o{/*alias=*/3, /*readonly=*/false, /*movable=*/false};

  const mj::Value lda_b = b.shl(lda_in, b.ci64(3));
  const mj::Value a1_in = b.add(a0_in, lda_b);
  const mj::Value a2_in = b.add(a1_in, lda_b);
  const mj::Value a3_in = b.add(a2_in, lda_b);

  const std::vector<mj::Type> lp2 = {
      mj::Type::I64,  mj::Type::I64,  mj::Type::I64,  mj::Type::I64,
      mj::Type::I64,  mj::Type::I64,  mj::Type::F64V, mj::Type::F64V,
      mj::Type::F64V, mj::Type::F64V, mj::Type::F64V, mj::Type::F64V,
      mj::Type::F64V, mj::Type::F64V};
  const std::vector<mj::Type> lp = {
      mj::Type::I64,  mj::Type::I64, mj::Type::I64,  mj::Type::I64,
      mj::Type::I64,  mj::Type::I64, mj::Type::F64V, mj::Type::F64V,
      mj::Type::F64V, mj::Type::F64V};
  const std::vector<mj::Type> lps = {
      mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
      mj::Type::I64, mj::Type::I64, mj::Type::F64, mj::Type::F64,
      mj::Type::F64, mj::Type::F64};
  const std::vector<mj::Type> ep = {mj::Type::F64V, mj::Type::F64V,
                                    mj::Type::F64V, mj::Type::F64V};

  const mj::Block pre2 = b.block();
  const mj::Block hdr2 = b.block(lp2);
  const mj::Block body2 = b.block();
  const mj::Block merge2 = b.block(lp2);
  const mj::Block pre_v = b.block(lp);
  const mj::Block hdr_v = b.block(lp);
  const mj::Block body_v = b.block();
  const mj::Block reduce_blk = b.block(ep);
  const mj::Block pre_s = b.block(lps);
  const mj::Block hdr_s = b.block(lps);
  const mj::Block body_s = b.block();
  const mj::Block done =
      b.block({mj::Type::F64, mj::Type::F64, mj::Type::F64, mj::Type::F64});

  const mj::Value zero_v = b.splat(b.cf64(0.0));
  b.br(pre2);
  b.set_block(pre2);
  b.br(hdr2, {m_in, a0_in, a1_in, a2_in, a3_in, x_in, zero_v, zero_v, zero_v,
              zero_v, zero_v, zero_v, zero_v, zero_v});

  auto step_vec = [&](mj::Value p0, mj::Value p1, mj::Value p2, mj::Value p3,
                      mj::Value px, int disp, mj::Value& c0, mj::Value& c1,
                      mj::Value& c2, mj::Value& c3) {
    const mj::Value xv = b.load(mj::Type::F64V, px, disp, tag_x);
    const mj::Value v0 = b.load(mj::Type::F64V, p0, disp, tag_a);
    const mj::Value v1 = b.load(mj::Type::F64V, p1, disp, tag_a);
    const mj::Value v2 = b.load(mj::Type::F64V, p2, disp, tag_a);
    const mj::Value v3 = b.load(mj::Type::F64V, p3, disp, tag_a);
    c0 = target.has_fma ? b.fma(v0, xv, c0, mj::FmaKind::MulAdd)
                        : b.add(b.mul(v0, xv), c0);
    c1 = target.has_fma ? b.fma(v1, xv, c1, mj::FmaKind::MulAdd)
                        : b.add(b.mul(v1, xv), c1);
    c2 = target.has_fma ? b.fma(v2, xv, c2, mj::FmaKind::MulAdd)
                        : b.add(b.mul(v2, xv), c2);
    c3 = target.has_fma ? b.fma(v3, xv, c3, mj::FmaKind::MulAdd)
                        : b.add(b.mul(v3, xv), c3);
  };

  b.set_block(hdr2);
  const mj::Value r2 = b.param(hdr2, 0);
  const mj::Value p2_0 = b.param(hdr2, 1), p2_1 = b.param(hdr2, 2),
                  p2_2 = b.param(hdr2, 3), p2_3 = b.param(hdr2, 4),
                  p2_x = b.param(hdr2, 5);
  mj::Value c0a = b.param(hdr2, 6), c1a = b.param(hdr2, 7),
            c2a = b.param(hdr2, 8), c3a = b.param(hdr2, 9);
  mj::Value c0b = b.param(hdr2, 10), c1b = b.param(hdr2, 11),
            c2b = b.param(hdr2, 12), c3b = b.param(hdr2, 13);
  const mj::Value step2 = b.ci64(2 * lanes);
  const mj::Value step2_b = b.ci64(2 * lanes * 8);
  b.br_cond(b.cmp(mj::Cond::Ge, r2, step2), body2, {}, merge2,
            {r2, p2_0, p2_1, p2_2, p2_3, p2_x, c0a, c1a, c2a, c3a, c0b, c1b,
             c2b, c3b});

  b.set_block(body2);
  step_vec(p2_0, p2_1, p2_2, p2_3, p2_x, 0, c0a, c1a, c2a, c3a);
  step_vec(p2_0, p2_1, p2_2, p2_3, p2_x, lanes * 8, c0b, c1b, c2b, c3b);
  b.br(hdr2, {b.sub(r2, step2), b.add(p2_0, step2_b), b.add(p2_1, step2_b),
              b.add(p2_2, step2_b), b.add(p2_3, step2_b), b.add(p2_x, step2_b),
              c0a, c1a, c2a, c3a, c0b, c1b, c2b, c3b});

  b.set_block(merge2);
  b.br(pre_v, {b.param(merge2, 0), b.param(merge2, 1), b.param(merge2, 2),
               b.param(merge2, 3), b.param(merge2, 4), b.param(merge2, 5),
               b.add(b.param(merge2, 6), b.param(merge2, 10)),
               b.add(b.param(merge2, 7), b.param(merge2, 11)),
               b.add(b.param(merge2, 8), b.param(merge2, 12)),
               b.add(b.param(merge2, 9), b.param(merge2, 13))});

  b.set_block(pre_v);
  b.br(hdr_v, {b.param(pre_v, 0), b.param(pre_v, 1), b.param(pre_v, 2),
               b.param(pre_v, 3), b.param(pre_v, 4), b.param(pre_v, 5),
               b.param(pre_v, 6), b.param(pre_v, 7), b.param(pre_v, 8),
               b.param(pre_v, 9)});

  b.set_block(hdr_v);
  const mj::Value rv = b.param(hdr_v, 0);
  const mj::Value pv_0 = b.param(hdr_v, 1), pv_1 = b.param(hdr_v, 2),
                  pv_2 = b.param(hdr_v, 3), pv_3 = b.param(hdr_v, 4),
                  pv_x = b.param(hdr_v, 5);
  mj::Value cv_0 = b.param(hdr_v, 6), cv_1 = b.param(hdr_v, 7),
            cv_2 = b.param(hdr_v, 8), cv_3 = b.param(hdr_v, 9);
  const mj::Value step_v = b.ci64(lanes);
  const mj::Value step_vb = b.ci64(lanes * 8);
  b.br_cond(b.cmp(mj::Cond::Ge, rv, step_v), body_v, {}, reduce_blk,
            {cv_0, cv_1, cv_2, cv_3});

  b.set_block(body_v);
  step_vec(pv_0, pv_1, pv_2, pv_3, pv_x, 0, cv_0, cv_1, cv_2, cv_3);
  b.br(hdr_v, {b.sub(rv, step_v), b.add(pv_0, step_vb), b.add(pv_1, step_vb),
               b.add(pv_2, step_vb), b.add(pv_3, step_vb), b.add(pv_x, step_vb),
               cv_0, cv_1, cv_2, cv_3});

  b.set_block(reduce_blk);
  const mj::Value hs0 = emit_hsum(b, lanes, b.param(reduce_blk, 0));
  const mj::Value hs1 = emit_hsum(b, lanes, b.param(reduce_blk, 1));
  const mj::Value hs2 = emit_hsum(b, lanes, b.param(reduce_blk, 2));
  const mj::Value hs3 = emit_hsum(b, lanes, b.param(reduce_blk, 3));
  b.br(pre_s, {rv, pv_0, pv_1, pv_2, pv_3, pv_x, hs0, hs1, hs2, hs3});

  b.set_block(pre_s);
  b.br(hdr_s, {b.param(pre_s, 0), b.param(pre_s, 1), b.param(pre_s, 2),
               b.param(pre_s, 3), b.param(pre_s, 4), b.param(pre_s, 5),
               b.param(pre_s, 6), b.param(pre_s, 7), b.param(pre_s, 8),
               b.param(pre_s, 9)});

  b.set_block(hdr_s);
  const mj::Value rs = b.param(hdr_s, 0);
  const mj::Value ps_0 = b.param(hdr_s, 1), ps_1 = b.param(hdr_s, 2),
                  ps_2 = b.param(hdr_s, 3), ps_3 = b.param(hdr_s, 4),
                  ps_x = b.param(hdr_s, 5);
  const mj::Value s0 = b.param(hdr_s, 6), s1 = b.param(hdr_s, 7),
                  s2 = b.param(hdr_s, 8), s3 = b.param(hdr_s, 9);
  b.br_cond(b.cmp(mj::Cond::Gt, rs, b.ci64(0)), body_s, {}, done,
            {s0, s1, s2, s3});

  b.set_block(body_s);
  const mj::Value xs = b.load(mj::Type::F64, ps_x, 0, tag_x);
  const mj::Value d0 = b.load(mj::Type::F64, ps_0, 0, tag_a);
  const mj::Value d1 = b.load(mj::Type::F64, ps_1, 0, tag_a);
  const mj::Value d2 = b.load(mj::Type::F64, ps_2, 0, tag_a);
  const mj::Value d3 = b.load(mj::Type::F64, ps_3, 0, tag_a);
  const mj::Value ns0 = target.has_fma ? b.fma(d0, xs, s0, mj::FmaKind::MulAdd)
                                       : b.add(b.mul(d0, xs), s0);
  const mj::Value ns1 = target.has_fma ? b.fma(d1, xs, s1, mj::FmaKind::MulAdd)
                                       : b.add(b.mul(d1, xs), s1);
  const mj::Value ns2 = target.has_fma ? b.fma(d2, xs, s2, mj::FmaKind::MulAdd)
                                       : b.add(b.mul(d2, xs), s2);
  const mj::Value ns3 = target.has_fma ? b.fma(d3, xs, s3, mj::FmaKind::MulAdd)
                                       : b.add(b.mul(d3, xs), s3);
  b.br(hdr_s,
       {b.sub(rs, b.ci64(1)), b.add(ps_0, b.ci64(8)), b.add(ps_1, b.ci64(8)),
        b.add(ps_2, b.ci64(8)), b.add(ps_3, b.ci64(8)), b.add(ps_x, b.ci64(8)),
        ns0, ns1, ns2, ns3});

  b.set_block(done);
  b.store(b.param(done, 0), out_in, 0, tag_o);
  b.store(b.param(done, 1), out_in, 8, tag_o);
  b.store(b.param(done, 2), out_in, 16, tag_o);
  b.store(b.param(done, 3), out_in, 24, tag_o);
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

// 4-column rank-1 outer product update kernel for GER:
//   A[i + c*lda] += sy4[c] * x[i]   for c = 0..3, i = 0..m-1
// Signature: void ger4(int64_t m, const double* x, const double* sy4,
//                      double* a, int64_t lda)
bool build_ger4_kernel(const mj::Target& target, mj::Code& code,
                       std::string* err) {
  const int lanes = target.f64_lanes();
  mj::Function fn;
  const mj::Sig sig{mj::Type::Void,
                    {mj::Type::I64, mj::Type::I64, mj::Type::I64, mj::Type::I64,
                     mj::Type::I64},
                    0b01110};
  mj::Builder b(fn, lanes, sig);

  const mj::Value m_in = b.arg(0);
  const mj::Value x_in = b.arg(1);
  const mj::Value sy_in = b.arg(2);
  const mj::Value a0_in = b.arg(3);
  const mj::Value lda_in = b.arg(4);

  const mj::MemTag tag_x{/*alias=*/1, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_sy{/*alias=*/2, /*readonly=*/true, /*movable=*/false};
  const mj::MemTag tag_a{/*alias=*/3, /*readonly=*/false, /*movable=*/false};

  const mj::Value lda_b = b.shl(lda_in, b.ci64(3));
  const mj::Value a1_in = b.add(a0_in, lda_b);
  const mj::Value a2_in = b.add(a1_in, lda_b);
  const mj::Value a3_in = b.add(a2_in, lda_b);

  const mj::Value y0_s = b.load(mj::Type::F64, sy_in, 0, tag_sy);
  const mj::Value y1_s = b.load(mj::Type::F64, sy_in, 8, tag_sy);
  const mj::Value y2_s = b.load(mj::Type::F64, sy_in, 16, tag_sy);
  const mj::Value y3_s = b.load(mj::Type::F64, sy_in, 24, tag_sy);
  const mj::Value y0_v = b.splat(y0_s);
  const mj::Value y1_v = b.splat(y1_s);
  const mj::Value y2_v = b.splat(y2_s);
  const mj::Value y3_v = b.splat(y3_s);

  auto emit_vec = [&](mj::Value xp, mj::Value p0, mj::Value p1, mj::Value p2,
                      mj::Value p3, int disp) {
    const mj::Value xv = b.load(mj::Type::F64V, xp, disp, tag_x);
    mj::Value v0 = b.load(mj::Type::F64V, p0, disp, tag_a);
    mj::Value v1 = b.load(mj::Type::F64V, p1, disp, tag_a);
    mj::Value v2 = b.load(mj::Type::F64V, p2, disp, tag_a);
    mj::Value v3 = b.load(mj::Type::F64V, p3, disp, tag_a);
    v0 = target.has_fma ? b.fma(y0_v, xv, v0, mj::FmaKind::MulAdd)
                        : b.add(b.mul(y0_v, xv), v0);
    v1 = target.has_fma ? b.fma(y1_v, xv, v1, mj::FmaKind::MulAdd)
                        : b.add(b.mul(y1_v, xv), v1);
    v2 = target.has_fma ? b.fma(y2_v, xv, v2, mj::FmaKind::MulAdd)
                        : b.add(b.mul(y2_v, xv), v2);
    v3 = target.has_fma ? b.fma(y3_v, xv, v3, mj::FmaKind::MulAdd)
                        : b.add(b.mul(y3_v, xv), v3);
    b.store(v0, p0, disp, tag_a);
    b.store(v1, p1, disp, tag_a);
    b.store(v2, p2, disp, tag_a);
    b.store(v3, p3, disp, tag_a);
  };

  const std::vector<mj::Type> lp = {mj::Type::I64, mj::Type::I64,
                                    mj::Type::I64, mj::Type::I64,
                                    mj::Type::I64, mj::Type::I64};
  const mj::Block pre2 = b.block();
  const mj::Block hdr2 = b.block(lp);
  const mj::Block body2 = b.block();
  const mj::Block pre_v = b.block(lp);
  const mj::Block hdr_v = b.block(lp);
  const mj::Block body_v = b.block();
  const mj::Block pre_s = b.block(lp);
  const mj::Block hdr_s = b.block(lp);
  const mj::Block body_s = b.block();
  const mj::Block done = b.block();

  b.br(pre2);
  b.set_block(pre2);
  b.br(hdr2, {m_in, x_in, a0_in, a1_in, a2_in, a3_in});

  b.set_block(hdr2);
  const mj::Value r2 = b.param(hdr2, 0);
  const mj::Value x2 = b.param(hdr2, 1), p2_0 = b.param(hdr2, 2),
                  p2_1 = b.param(hdr2, 3), p2_2 = b.param(hdr2, 4),
                  p2_3 = b.param(hdr2, 5);
  const mj::Value step2 = b.ci64(2 * lanes);
  const mj::Value step2_b = b.ci64(2 * lanes * 8);
  b.br_cond(b.cmp(mj::Cond::Ge, r2, step2), body2, {}, pre_v,
            {r2, x2, p2_0, p2_1, p2_2, p2_3});

  b.set_block(body2);
  emit_vec(x2, p2_0, p2_1, p2_2, p2_3, 0);
  emit_vec(x2, p2_0, p2_1, p2_2, p2_3, lanes * 8);
  b.br(hdr2,
       {b.sub(r2, step2), b.add(x2, step2_b), b.add(p2_0, step2_b),
        b.add(p2_1, step2_b), b.add(p2_2, step2_b), b.add(p2_3, step2_b)});

  b.set_block(pre_v);
  b.br(hdr_v, {b.param(pre_v, 0), b.param(pre_v, 1), b.param(pre_v, 2),
               b.param(pre_v, 3), b.param(pre_v, 4), b.param(pre_v, 5)});

  b.set_block(hdr_v);
  const mj::Value rv = b.param(hdr_v, 0);
  const mj::Value xv = b.param(hdr_v, 1), pv_0 = b.param(hdr_v, 2),
                  pv_1 = b.param(hdr_v, 3), pv_2 = b.param(hdr_v, 4),
                  pv_3 = b.param(hdr_v, 5);
  const mj::Value step_v = b.ci64(lanes);
  const mj::Value step_vb = b.ci64(lanes * 8);
  b.br_cond(b.cmp(mj::Cond::Ge, rv, step_v), body_v, {}, pre_s,
            {rv, xv, pv_0, pv_1, pv_2, pv_3});

  b.set_block(body_v);
  emit_vec(xv, pv_0, pv_1, pv_2, pv_3, 0);
  b.br(hdr_v,
       {b.sub(rv, step_v), b.add(xv, step_vb), b.add(pv_0, step_vb),
        b.add(pv_1, step_vb), b.add(pv_2, step_vb), b.add(pv_3, step_vb)});

  b.set_block(pre_s);
  b.br(hdr_s, {b.param(pre_s, 0), b.param(pre_s, 1), b.param(pre_s, 2),
               b.param(pre_s, 3), b.param(pre_s, 4), b.param(pre_s, 5)});

  b.set_block(hdr_s);
  const mj::Value rs = b.param(hdr_s, 0);
  const mj::Value xs_p = b.param(hdr_s, 1), ps_0 = b.param(hdr_s, 2),
                  ps_1 = b.param(hdr_s, 3), ps_2 = b.param(hdr_s, 4),
                  ps_3 = b.param(hdr_s, 5);
  b.br_cond(b.cmp(mj::Cond::Gt, rs, b.ci64(0)), body_s, {}, done, {});

  b.set_block(body_s);
  const mj::Value xs = b.load(mj::Type::F64, xs_p, 0, tag_x);
  mj::Value v0 = b.load(mj::Type::F64, ps_0, 0, tag_a);
  mj::Value v1 = b.load(mj::Type::F64, ps_1, 0, tag_a);
  mj::Value v2 = b.load(mj::Type::F64, ps_2, 0, tag_a);
  mj::Value v3 = b.load(mj::Type::F64, ps_3, 0, tag_a);
  v0 = target.has_fma ? b.fma(y0_s, xs, v0, mj::FmaKind::MulAdd)
                      : b.add(b.mul(y0_s, xs), v0);
  v1 = target.has_fma ? b.fma(y1_s, xs, v1, mj::FmaKind::MulAdd)
                      : b.add(b.mul(y1_s, xs), v1);
  v2 = target.has_fma ? b.fma(y2_s, xs, v2, mj::FmaKind::MulAdd)
                      : b.add(b.mul(y2_s, xs), v2);
  v3 = target.has_fma ? b.fma(y3_s, xs, v3, mj::FmaKind::MulAdd)
                      : b.add(b.mul(y3_s, xs), v3);
  b.store(v0, ps_0, 0, tag_a);
  b.store(v1, ps_1, 0, tag_a);
  b.store(v2, ps_2, 0, tag_a);
  b.store(v3, ps_3, 0, tag_a);
  b.br(hdr_s, {b.sub(rs, b.ci64(1)), b.add(xs_p, b.ci64(8)),
               b.add(ps_0, b.ci64(8)), b.add(ps_1, b.ci64(8)),
               b.add(ps_2, b.ci64(8)), b.add(ps_3, b.ci64(8))});

  b.set_block(done);
  b.ret();

  mj::CompileOptions opt;
  opt.optimize = true;
  opt.passes.hoist = true;
  opt.passes.promote = true;
  opt.passes.exits = true;
  opt.loop_align = 32;
  return mj::compile(fn, target, code, err, opt);
}

#ifdef VECLIFT_BLAS_BACKEND

// Cache-blocking parameters (single-core L1/L2/L3 friendly).
constexpr int64_t kKc = 256;
constexpr int64_t kMc = 96;    // multiple of 16, 8, and 4
constexpr int64_t kNc = 1008;  // multiple of 6 and 4

// Stack scratch size thresholds (doubles). Avoids heap allocations for
// small/medium GEMMs and factorizations without using thread_local storage.
constexpr size_t kStackPackDoubles = 8192;  // 64 KB (e.g. 96 x 85 or 64 x 128)

// Helper for 64-byte aligned temporary buffer (stack if small, heap if large).
template <size_t StackCount>
class AlignedScratch {
 public:
  explicit AlignedScratch(size_t n) : count_(n) {
    if (n <= StackCount) {
      ptr_ = stack_;
    } else {
      heap_.resize(n + 8);
      const auto addr = reinterpret_cast<std::uintptr_t>(heap_.data());
      const auto aligned = (addr + 63u) & ~static_cast<std::uintptr_t>(63u);
      ptr_ = reinterpret_cast<double*>(aligned);
    }
  }
  double* get() noexcept { return ptr_; }
  const double* get() const noexcept { return ptr_; }
  size_t size() const noexcept { return count_; }

 private:
  size_t count_;
  double* ptr_ = nullptr;
  alignas(64) double stack_[StackCount];
  std::vector<double> heap_;
};

// Signature: void gebp(int64_t k, const double* a_pack, const double* b_pack,
//                      double* c, int64_t ldc, const double* alpha_beta)
// When beta_zero is true, alpha_beta[0] is alpha and C is never read.
// When beta_zero is false, alpha_beta[0] is alpha and alpha_beta[1] is beta.
using GebpFn = void (*)(int64_t k, const double* a_pack, const double* b_pack,
                        double* c, int64_t ldc, const double* alpha_beta);
using GemvN4Fn = void (*)(int64_t m, const double* a, int64_t lda,
                          const double* x4, double* y,
                          const double* alpha_beta);
using GemvT4Fn = void (*)(int64_t m, const double* a, int64_t lda,
                          const double* x, double* out4);
using Ger4Fn = void (*)(int64_t m, const double* x, const double* sy4,
                        double* a, int64_t lda);

struct MicroKernels {
  mj::OwnedExecSlab slab;
  GebpFn beta0 = nullptr;
  GebpFn betagen = nullptr;
  GemvN4Fn gemv_n4_b0 = nullptr;
  GemvN4Fn gemv_n4_bgen = nullptr;
  GemvT4Fn gemv_t_dot4 = nullptr;
  Ger4Fn ger4 = nullptr;
  Info info{};
};

mj::OnceCache<MicroKernels> g_cache;

const MicroKernels* get_kernels() noexcept {
  return g_cache.get_or_init([](uint64_t, MicroKernels& mk) -> bool {
    const mj::Target target = mj::Target::host();
    if (!mj::host_can_run(target) || !mj::install_supported()) return false;
    const int lanes = target.f64_lanes();
    int mr = 0, nr = 0;
    default_tile(target, &mr, &nr);

    mj::Code codes[6];
    std::string err;
    if (!build_gebp_kernel(target, mr, nr, true, codes[0], &err) ||
        !build_gebp_kernel(target, mr, nr, false, codes[1], &err) ||
        !build_gemv_n4_kernel(target, true, codes[2], &err) ||
        !build_gemv_n4_kernel(target, false, codes[3], &err) ||
        !build_gemv_t_dot4_kernel(target, codes[4], &err) ||
        !build_ger4_kernel(target, codes[5], &err)) {
      return false;
    }
    if (!mk.slab.install(codes, 6, &err)) {
      return false;
    }
    mk.beta0 = mk.slab.entry_as<GebpFn>(0);
    mk.betagen = mk.slab.entry_as<GebpFn>(1);
    mk.gemv_n4_b0 = mk.slab.entry_as<GemvN4Fn>(2);
    mk.gemv_n4_bgen = mk.slab.entry_as<GemvN4Fn>(3);
    mk.gemv_t_dot4 = mk.slab.entry_as<GemvT4Fn>(4);
    mk.ger4 = mk.slab.entry_as<Ger4Fn>(5);
    mk.info.available = true;
    mk.info.mr = mr;
    mk.info.nr = nr;
    mk.info.lanes = lanes;
    mk.info.has_fma = target.has_fma;
    mk.info.spills_beta0 = codes[0].spills;
    mk.info.spills_betagen = codes[1].spills;
    mk.info.code_bytes_beta0 = codes[0].bytes.size();
    mk.info.code_bytes_betagen = codes[1].bytes.size();
    mk.info.target_name = target.name();
    return true;
  });
}

// ---- Packing routines ------------------------------------------------------
// Pack a dim x k panel (or k x dim panel) into micro-panels of width `panel`.
// Layout for micro-panel starting at i0: for p in [0, k): `panel` consecutive
// doubles. When `col_contiguous` is true, src[i + p*ld] is contiguous along i;
// otherwise src[p + i*ld] is contiguous along p.
void pack_panel(bool col_contiguous, int64_t dim, int64_t k, const double* src,
                int64_t ld, int64_t panel, double* dst) {
  for (int64_t i = 0; i < dim; i += panel) {
    const int64_t ib = std::min(panel, dim - i);
    double* out = dst + i * k;
    if (col_contiguous) {
      if (ib == panel) {
        for (int64_t p = 0; p < k; ++p) {
          std::memcpy(out, src + i + p * ld,
                      static_cast<size_t>(panel) * sizeof(double));
          out += panel;
        }
      } else {
        for (int64_t p = 0; p < k; ++p) {
          std::memcpy(out, src + i + p * ld,
                      static_cast<size_t>(ib) * sizeof(double));
          std::memset(out + ib, 0,
                      static_cast<size_t>(panel - ib) * sizeof(double));
          out += panel;
        }
      }
    } else {
      // Tile over r and p so reads along columns of src stay cache-friendly.
      for (int64_t r = 0; r < ib; ++r) {
        const double* col = src + (i + r) * ld;
        double* dst_r = out + r;
        for (int64_t p = 0; p < k; ++p) {
          dst_r[p * panel] = col[p];
        }
      }
      if (ib < panel) {
        for (int64_t p = 0; p < k; ++p) {
          std::memset(out + p * panel + ib, 0,
                      static_cast<size_t>(panel - ib) * sizeof(double));
        }
      }
    }
  }
}

bool has_nonzero_tau(const double* tau, int64_t count, int64_t stride = 1) {
  for (int64_t i = 0; i < count; ++i) {
    if (tau[i * stride] != 0.0) return true;
  }
  return false;
}

bool has_any_zero_tau(const double* tau, int64_t count) {
  for (int64_t i = 0; i < count; ++i) {
    if (tau[i] == 0.0) return true;
  }
  return false;
}

// Apply reflectors in [j0, j0 + jb) individually, skipping tau[i] == 0.0 so a
// mixed zero/nonzero block never multiplies an Inf in C by 0 to produce NaN.
void orm2r_block(bool left, bool trans, int64_t nq, int64_t m, int64_t n,
                 int64_t j0, int64_t jb, const double* a, int64_t lda,
                 const double* tau, double* c, int64_t ldc) {
  const bool forward = (left == trans);
  const int64_t start = forward ? j0 : (j0 + jb - 1);
  const int64_t end = forward ? (j0 + jb) : (j0 - 1);
  const int64_t step = forward ? 1 : -1;
  for (int64_t i = start; i != end; i += step) {
    const double t = tau[i];
    if (t == 0.0) continue;
    const double* v = a + (i + 1) + i * lda;
    const int64_t vlen = nq - i - 1;
    if (left) {
      for (int64_t col = 0; col < n; ++col) {
        double* cc = c + i + col * ldc;
        double dot = cc[0];  // implicit 1 at v[0]
        for (int64_t r = 0; r < vlen; ++r) dot += v[r] * cc[r + 1];
        const double s = t * dot;
        cc[0] -= s;
        for (int64_t r = 0; r < vlen; ++r) cc[r + 1] -= s * v[r];
      }
    } else {
      for (int64_t row = 0; row < m; ++row) {
        double dot = c[row + i * ldc];  // implicit 1 at v[0]
        for (int64_t r = 0; r < vlen; ++r)
          dot += c[row + (i + 1 + r) * ldc] * v[r];
        const double s = t * dot;
        c[row + i * ldc] -= s;
        for (int64_t r = 0; r < vlen; ++r)
          c[row + (i + 1 + r) * ldc] -= s * v[r];
      }
    }
  }
}

void scale_matrix(int64_t m, int64_t n, double beta, double* c, int64_t ldc) {
  if (beta == 0.0) {
    for (int64_t j = 0; j < n; ++j)
      std::memset(c + j * ldc, 0, static_cast<size_t>(m) * sizeof(double));
  } else if (beta != 1.0) {
    for (int64_t j = 0; j < n; ++j) {
      double* col = c + j * ldc;
      for (int64_t i = 0; i < m; ++i) col[i] *= beta;
    }
  }
}

void scale_triangle(bool lower, int64_t n, double beta, double* c,
                    int64_t ldc) {
  if (beta == 1.0) return;
  if (beta == 0.0) {
    for (int64_t j = 0; j < n; ++j) {
      if (lower) {
        std::memset(c + j + j * ldc, 0,
                    static_cast<size_t>(n - j) * sizeof(double));
      } else {
        std::memset(c + j * ldc, 0,
                    static_cast<size_t>(j + 1) * sizeof(double));
      }
    }
  } else {
    for (int64_t j = 0; j < n; ++j) {
      const int64_t r0 = lower ? j : 0;
      const int64_t r1 = lower ? n : j + 1;
      double* col = c + j * ldc;
      for (int64_t i = r0; i < r1; ++i) col[i] *= beta;
    }
  }
}

int64_t matrix_span(bool trans, int64_t rows, int64_t cols, int64_t ld) {
  const int64_t real_rows = trans ? cols : rows;
  const int64_t real_cols = trans ? rows : cols;
  if (real_rows <= 0 || real_cols <= 0) return 0;
  return (real_cols - 1) * ld + real_rows;
}

void gemm_impl(const MicroKernels* mk, bool trans_a, bool trans_b, int64_t m,
               int64_t n, int64_t k, double alpha, const double* a, int64_t lda,
               const double* b, int64_t ldb, double beta, double* c,
               int64_t ldc) {
  if (m <= 0 || n <= 0) return;
  if (k <= 0 || alpha == 0.0) {
    scale_matrix(m, n, beta, c, ldc);
    return;
  }

  const int64_t mr = mk->info.mr;
  const int64_t nr = mk->info.nr;
  const int64_t kc_max = std::min(kKc, k);
  const int64_t mc_max = std::min(kMc, ((m + mr - 1) / mr) * mr);
  const int64_t nc_max = std::min(kNc, ((n + nr - 1) / nr) * nr);

  AlignedScratch<kStackPackDoubles> a_buf(static_cast<size_t>(mc_max * kc_max));
  AlignedScratch<kStackPackDoubles> b_buf(static_cast<size_t>(kc_max * nc_max));
  double* a_pack = a_buf.get();
  double* b_pack = b_buf.get();
  alignas(64) double c_tmp[kMaxMr * kMaxNr];

  const double ab_one[2] = {alpha, 0.0};

  for (int64_t jc = 0; jc < n; jc += nc_max) {
    const int64_t nc = std::min(nc_max, n - jc);
    for (int64_t pc = 0; pc < k; pc += kc_max) {
      const int64_t kc = std::min(kc_max, k - pc);
      const double beta_p = (pc == 0) ? beta : 1.0;
      const bool b_zero = (beta_p == 0.0);
      const double ab[2] = {alpha, beta_p};
      const GebpFn micro = b_zero ? mk->beta0 : mk->betagen;

      const double* b_ptr = trans_b ? (b + jc + pc * ldb) : (b + pc + jc * ldb);
      pack_panel(trans_b, nc, kc, b_ptr, ldb, nr, b_pack);

      for (int64_t ic = 0; ic < m; ic += mc_max) {
        const int64_t mc = std::min(mc_max, m - ic);
        const double* a_ptr =
            trans_a ? (a + pc + ic * lda) : (a + ic + pc * lda);
        pack_panel(!trans_a, mc, kc, a_ptr, lda, mr, a_pack);

        for (int64_t jr = 0; jr < nc; jr += nr) {
          const int64_t jb = std::min(nr, nc - jr);
          const double* bp = b_pack + jr * kc;
          for (int64_t ir = 0; ir < mc; ir += mr) {
            const int64_t ib = std::min(mr, mc - ir);
            const double* ap = a_pack + ir * kc;
            double* cp = c + (ic + ir) + (jc + jr) * ldc;
            if (ib == mr && jb == nr) {
              call_entry(micro, kc, ap, bp, cp, ldc, ab);
            } else {
              call_entry(mk->beta0, kc, ap, bp, c_tmp, mr, ab_one);
              if (b_zero) {
                for (int64_t jj = 0; jj < jb; ++jj)
                  for (int64_t ii = 0; ii < ib; ++ii)
                    cp[ii + jj * ldc] = c_tmp[ii + jj * mr];
              } else {
                for (int64_t jj = 0; jj < jb; ++jj)
                  for (int64_t ii = 0; ii < ib; ++ii)
                    cp[ii + jj * ldc] =
                        c_tmp[ii + jj * mr] + beta_p * cp[ii + jj * ldc];
              }
            }
          }
        }
      }
    }
  }
}

inline bool safe_reciprocal(double d, double* inv_out) noexcept {
  const double ad = std::abs(d);
  if (ad >= 1e-150 && ad <= 1e150) {
    *inv_out = 1.0 / d;
    return true;
  }
  *inv_out = 0.0;
  return false;
}

inline double div_with_reciprocal(double v, double d, double inv_d) noexcept {
  const double q = v * inv_d;
  const double aq = std::abs(q);
  if (v != 0.0 && !(aq >= 1e-300 && aq <= 1e300)) return v / d;
  return q;
}

template <bool Lower, bool Trans, bool Unit, int TileJ>
void trsm_left_tile(int64_t m, const double* a, int64_t lda, double* b,
                    int64_t ldb, const double* inv) {
  auto divk = [&](double x, int64_t k) noexcept -> double {
    if constexpr (Unit) {
      return x;
    } else {
      const double id = inv[k];
      if (id != 0.0) return div_with_reciprocal(x, a[k + k * lda], id);
      return x / a[k + k * lda];
    }
  };
  double* bp[TileJ];
  for (int t = 0; t < TileJ; ++t) bp[t] = b + t * ldb;

  if constexpr (!Trans && Lower) {
    for (int64_t k = 0; k < m; ++k) {
      double x[TileJ];
      for (int t = 0; t < TileJ; ++t) {
        x[t] = divk(bp[t][k], k);
        bp[t][k] = x[t];
      }
      const double* ak = a + k * lda;
      for (int64_t i = k + 1; i < m; ++i) {
        const double aik = ak[i];
        for (int t = 0; t < TileJ; ++t) bp[t][i] -= aik * x[t];
      }
    }
  } else if constexpr (Trans && Lower) {
    for (int64_t i = m - 1; i >= 0; --i) {
      double s[TileJ];
      for (int t = 0; t < TileJ; ++t) s[t] = bp[t][i];
      const double* ai = a + i * lda;
      for (int64_t k = i + 1; k < m; ++k) {
        const double aki = ai[k];
        for (int t = 0; t < TileJ; ++t) s[t] -= aki * bp[t][k];
      }
      for (int t = 0; t < TileJ; ++t) bp[t][i] = divk(s[t], i);
    }
  } else if constexpr (!Trans && !Lower) {
    for (int64_t k = m - 1; k >= 0; --k) {
      double x[TileJ];
      for (int t = 0; t < TileJ; ++t) {
        x[t] = divk(bp[t][k], k);
        bp[t][k] = x[t];
      }
      const double* ak = a + k * lda;
      for (int64_t i = 0; i < k; ++i) {
        const double aik = ak[i];
        for (int t = 0; t < TileJ; ++t) bp[t][i] -= aik * x[t];
      }
    }
  } else {
    for (int64_t i = 0; i < m; ++i) {
      double s[TileJ];
      for (int t = 0; t < TileJ; ++t) s[t] = bp[t][i];
      const double* ai = a + i * lda;
      for (int64_t k = 0; k < i; ++k) {
        const double aki = ai[k];
        for (int t = 0; t < TileJ; ++t) s[t] -= aki * bp[t][k];
      }
      for (int t = 0; t < TileJ; ++t) bp[t][i] = divk(s[t], i);
    }
  }
}

template <bool Lower, bool Trans, bool Unit>
void trsm_left_dispatch(int64_t m, int64_t n, const double* a, int64_t lda,
                        double* b, int64_t ldb) {
  AlignedScratch<64> inv_buf(static_cast<size_t>(Unit ? 1 : m));
  double* inv = inv_buf.get();
  if constexpr (!Unit) {
    for (int64_t k = 0; k < m; ++k) safe_reciprocal(a[k + k * lda], &inv[k]);
  }
  int64_t j = 0;
  for (; j + 7 < n; j += 8)
    trsm_left_tile<Lower, Trans, Unit, 8>(m, a, lda, b + j * ldb, ldb, inv);
  for (; j + 3 < n; j += 4)
    trsm_left_tile<Lower, Trans, Unit, 4>(m, a, lda, b + j * ldb, ldb, inv);
  for (; j < n; ++j)
    trsm_left_tile<Lower, Trans, Unit, 1>(m, a, lda, b + j * ldb, ldb, inv);
}

void trsm_unblocked(bool left, bool lower, bool trans, bool unit, int64_t m,
                    int64_t n, double alpha, const double* a, int64_t lda,
                    double* b, int64_t ldb) {
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    scale_matrix(m, n, 0.0, b, ldb);
    return;
  }
  if (left) {
    if (alpha != 1.0) {
      for (int64_t j = 0; j < n; ++j) {
        double* bj = b + j * ldb;
        for (int64_t i = 0; i < m; ++i) bj[i] *= alpha;
      }
    }
    const int mode = (lower ? 4 : 0) | (trans ? 2 : 0) | (unit ? 1 : 0);
    switch (mode) {
      case 0:
        trsm_left_dispatch<false, false, false>(m, n, a, lda, b, ldb);
        return;
      case 1:
        trsm_left_dispatch<false, false, true>(m, n, a, lda, b, ldb);
        return;
      case 2:
        trsm_left_dispatch<false, true, false>(m, n, a, lda, b, ldb);
        return;
      case 3:
        trsm_left_dispatch<false, true, true>(m, n, a, lda, b, ldb);
        return;
      case 4:
        trsm_left_dispatch<true, false, false>(m, n, a, lda, b, ldb);
        return;
      case 5:
        trsm_left_dispatch<true, false, true>(m, n, a, lda, b, ldb);
        return;
      case 6:
        trsm_left_dispatch<true, true, false>(m, n, a, lda, b, ldb);
        return;
      default:
        trsm_left_dispatch<true, true, true>(m, n, a, lda, b, ldb);
        return;
    }
  } else {
    if (alpha != 1.0) {
      for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i < m; ++i) b[i + j * ldb] *= alpha;
    }
    if (!trans) {
      if (lower) {
        for (int64_t j = n - 1; j >= 0; --j) {
          double* bj = b + j * ldb;
          if (!unit) {
            const double diag = a[j + j * lda];
            double inv_d = 0.0;
            if (safe_reciprocal(diag, &inv_d)) {
              for (int64_t i = 0; i < m; ++i)
                bj[i] = div_with_reciprocal(bj[i], diag, inv_d);
            } else {
              for (int64_t i = 0; i < m; ++i) bj[i] /= diag;
            }
          }
          for (int64_t k = 0; k < j; ++k) {
            const double akj = a[j + k * lda];
            double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bk[i] -= akj * bj[i];
          }
        }
      } else {
        for (int64_t j = 0; j < n; ++j) {
          double* bj = b + j * ldb;
          if (!unit) {
            const double diag = a[j + j * lda];
            double inv_d = 0.0;
            if (safe_reciprocal(diag, &inv_d)) {
              for (int64_t i = 0; i < m; ++i)
                bj[i] = div_with_reciprocal(bj[i], diag, inv_d);
            } else {
              for (int64_t i = 0; i < m; ++i) bj[i] /= diag;
            }
          }
          for (int64_t k = j + 1; k < n; ++k) {
            const double ajk = a[j + k * lda];
            double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bk[i] -= ajk * bj[i];
          }
        }
      }
    } else {
      if (lower) {
        for (int64_t j = 0; j < n; ++j) {
          double* bj = b + j * ldb;
          for (int64_t k = 0; k < j; ++k) {
            const double ajk = a[j + k * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] -= ajk * bk[i];
          }
          if (!unit) {
            const double diag = a[j + j * lda];
            double inv_d = 0.0;
            if (safe_reciprocal(diag, &inv_d)) {
              for (int64_t i = 0; i < m; ++i)
                bj[i] = div_with_reciprocal(bj[i], diag, inv_d);
            } else {
              for (int64_t i = 0; i < m; ++i) bj[i] /= diag;
            }
          }
        }
      } else {
        for (int64_t j = n - 1; j >= 0; --j) {
          double* bj = b + j * ldb;
          for (int64_t k = j + 1; k < n; ++k) {
            const double ajk = a[j + k * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] -= ajk * bk[i];
          }
          if (!unit) {
            const double diag = a[j + j * lda];
            double inv_d = 0.0;
            if (safe_reciprocal(diag, &inv_d)) {
              for (int64_t i = 0; i < m; ++i)
                bj[i] = div_with_reciprocal(bj[i], diag, inv_d);
            } else {
              for (int64_t i = 0; i < m; ++i) bj[i] /= diag;
            }
          }
        }
      }
    }
  }
}

void trsm_rec(const MicroKernels* mk, bool left, bool lower, bool trans,
              bool unit, int64_t m, int64_t n, double alpha, const double* a,
              int64_t lda, double* b, int64_t ldb) {
  constexpr int64_t kBase = 16;
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    scale_matrix(m, n, 0.0, b, ldb);
    return;
  }
  const int64_t d = left ? m : n;
  const int64_t other = left ? n : m;
  if (d <= kBase || other <= 4) {
    trsm_unblocked(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
    return;
  }
  const int64_t k = ((d / 2) + 7) & ~int64_t{7};
  const int64_t k1 = (k >= d) ? (d / 2) : k;
  const int64_t k2 = d - k1;

  if (left) {
    const double* a00 = a;
    const double* a10 = a + k1;
    const double* a01 = a + k1 * lda;
    const double* a11 = a + k1 + k1 * lda;
    double* b0 = b;
    double* b1 = b + k1;
    if (!trans && lower) {
      trsm_rec(mk, true, true, false, unit, k1, n, alpha, a00, lda, b0, ldb);
      gemm_impl(mk, false, false, k2, n, k1, -1.0, a10, lda, b0, ldb, alpha, b1,
                ldb);
      trsm_rec(mk, true, true, false, unit, k2, n, 1.0, a11, lda, b1, ldb);
    } else if (trans && lower) {
      trsm_rec(mk, true, true, true, unit, k2, n, alpha, a11, lda, b1, ldb);
      gemm_impl(mk, true, false, k1, n, k2, -1.0, a10, lda, b1, ldb, alpha, b0,
                ldb);
      trsm_rec(mk, true, true, true, unit, k1, n, 1.0, a00, lda, b0, ldb);
    } else if (!trans && !lower) {
      trsm_rec(mk, true, false, false, unit, k2, n, alpha, a11, lda, b1, ldb);
      gemm_impl(mk, false, false, k1, n, k2, -1.0, a01, lda, b1, ldb, alpha, b0,
                ldb);
      trsm_rec(mk, true, false, false, unit, k1, n, 1.0, a00, lda, b0, ldb);
    } else {
      trsm_rec(mk, true, false, true, unit, k1, n, alpha, a00, lda, b0, ldb);
      gemm_impl(mk, true, false, k2, n, k1, -1.0, a01, lda, b0, ldb, alpha, b1,
                ldb);
      trsm_rec(mk, true, false, true, unit, k2, n, 1.0, a11, lda, b1, ldb);
    }
  } else {
    const double* a00 = a;
    const double* a10 = a + k1;
    const double* a01 = a + k1 * lda;
    const double* a11 = a + k1 + k1 * lda;
    double* b0 = b;
    double* b1 = b + k1 * ldb;
    if (!trans && lower) {
      trsm_rec(mk, false, true, false, unit, m, k2, alpha, a11, lda, b1, ldb);
      gemm_impl(mk, false, false, m, k1, k2, -1.0, b1, ldb, a10, lda, alpha, b0,
                ldb);
      trsm_rec(mk, false, true, false, unit, m, k1, 1.0, a00, lda, b0, ldb);
    } else if (trans && lower) {
      trsm_rec(mk, false, true, true, unit, m, k1, alpha, a00, lda, b0, ldb);
      gemm_impl(mk, false, true, m, k2, k1, -1.0, b0, ldb, a10, lda, alpha, b1,
                ldb);
      trsm_rec(mk, false, true, true, unit, m, k2, 1.0, a11, lda, b1, ldb);
    } else if (!trans && !lower) {
      trsm_rec(mk, false, false, false, unit, m, k1, alpha, a00, lda, b0, ldb);
      gemm_impl(mk, false, false, m, k2, k1, -1.0, b0, ldb, a01, lda, alpha, b1,
                ldb);
      trsm_rec(mk, false, false, false, unit, m, k2, 1.0, a11, lda, b1, ldb);
    } else {
      trsm_rec(mk, false, false, true, unit, m, k2, alpha, a11, lda, b1, ldb);
      gemm_impl(mk, false, true, m, k1, k2, -1.0, b1, ldb, a01, lda, alpha, b0,
                ldb);
      trsm_rec(mk, false, false, true, unit, m, k1, 1.0, a00, lda, b0, ldb);
    }
  }
}

void gemv_impl(const MicroKernels* mk, bool trans, int64_t m, int64_t n,
               double alpha, const double* a, int64_t lda, const double* x,
               double beta, double* y) {
  if (m <= 0 || n <= 0) {
    const int64_t y_len = trans ? n : m;
    if (y_len > 0) scale_matrix(y_len, 1, beta, y, 1);
    return;
  }
  const int64_t x_len = trans ? m : n;
  const int64_t y_len = trans ? n : m;
  if (alpha == 0.0) {
    scale_matrix(y_len, 1, beta, y, 1);
    return;
  }
  // Handle alpha != 1.0 without premature overflow or underflow:
  // If every nonzero alpha * x[j] stays normal, push alpha onto x (handles
  // alpha*A*x where A*x would overflow/underflow). Otherwise accumulate A*x
  // first and scale by alpha afterward (handles alpha*x overflowing or
  // underflowing). The alpha == 1.0 fast path has zero extra overhead.
  AlignedScratch<256> x_scaled(static_cast<size_t>(alpha != 1.0 ? x_len : 1));
  const double* x_eff = x;
  double post_alpha = 1.0;
  if (alpha != 1.0) {
    double* xs = x_scaled.get();
    bool all_normal = true;
    for (int64_t j = 0; j < x_len; ++j) {
      const double xj = x[j];
      const double sx = alpha * xj;
      xs[j] = sx;
      if (xj != 0.0 && !std::isnormal(sx)) {
        all_normal = false;
        break;
      }
    }
    if (all_normal) {
      x_eff = xs;
    } else {
      post_alpha = alpha;
    }
  }
  if (!trans) {
    // Strip rows into L1-resident chunks so y (or acc) stays hot across all n
    // columns.
    constexpr int64_t kRowStrip = 1024;
    const double ab_zero[2] = {1.0, 0.0};
    const double ab_init[2] = {1.0, beta};
    const double ab_acc[2] = {1.0, 1.0};
    alignas(64) double acc_buf[kRowStrip];
    const bool scale_post = (post_alpha != 1.0);
    for (int64_t i0 = 0; i0 < m; i0 += kRowStrip) {
      const int64_t ib = std::min(kRowStrip, m - i0);
      double* yi = y + i0;
      double* dst = scale_post ? acc_buf : yi;
      int64_t j = 0;
      if (j + 3 < n) {
        if (scale_post || beta == 0.0) {
          call_entry(mk->gemv_n4_b0, ib, a + i0 + j * lda, lda, x_eff + j, dst,
                     ab_zero);
        } else {
          call_entry(mk->gemv_n4_bgen, ib, a + i0 + j * lda, lda, x_eff + j,
                     dst, ab_init);
        }
        j += 4;
        for (; j + 3 < n; j += 4) {
          call_entry(mk->gemv_n4_bgen, ib, a + i0 + j * lda, lda, x_eff + j,
                     dst, ab_acc);
        }
      } else {
        scale_matrix(ib, 1, scale_post ? 0.0 : beta, dst, 1);
      }
      for (; j < n; ++j) {
        const double xj = x_eff[j];
        const double* col = a + i0 + j * lda;
        for (int64_t i = 0; i < ib; ++i) dst[i] += xj * col[i];
      }
      if (scale_post) {
        if (beta == 0.0) {
          for (int64_t i = 0; i < ib; ++i) yi[i] = post_alpha * acc_buf[i];
        } else {
          for (int64_t i = 0; i < ib; ++i)
            yi[i] = post_alpha * acc_buf[i] + beta * yi[i];
        }
      }
    }
  } else {
    int64_t j = 0;
    alignas(32) double out4[4];
    for (; j + 3 < n; j += 4) {
      call_entry(mk->gemv_t_dot4, m, a + j * lda, lda, x_eff, out4);
      if (beta == 0.0) {
        for (int c = 0; c < 4; ++c) y[j + c] = post_alpha * out4[c];
      } else {
        for (int c = 0; c < 4; ++c)
          y[j + c] = post_alpha * out4[c] + beta * y[j + c];
      }
    }
    for (; j < n; ++j) {
      const double* col = a + j * lda;
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      int64_t i = 0;
      for (; i + 3 < m; i += 4) {
        s0 += col[i + 0] * x_eff[i + 0];
        s1 += col[i + 1] * x_eff[i + 1];
        s2 += col[i + 2] * x_eff[i + 2];
        s3 += col[i + 3] * x_eff[i + 3];
      }
      double s = (s0 + s1) + (s2 + s3);
      for (; i < m; ++i) s += col[i] * x_eff[i];
      y[j] = (beta == 0.0) ? (post_alpha * s) : (post_alpha * s + beta * y[j]);
    }
  }
}

void ger_impl(const MicroKernels* mk, int64_t m, int64_t n, double alpha,
              const double* x, const double* y, double* a, int64_t lda) {
  if (m <= 0 || n <= 0 || alpha == 0.0) return;
  int64_t j = 0;
  alignas(32) double sy4[4];
  for (; j + 3 < n; j += 4) {
    sy4[0] = alpha * y[j + 0];
    sy4[1] = alpha * y[j + 1];
    sy4[2] = alpha * y[j + 2];
    sy4[3] = alpha * y[j + 3];
    call_entry(mk->ger4, m, x, sy4, a + j * lda, lda);
  }
  for (; j < n; ++j) {
    const double sy = alpha * y[j];
    double* col = a + j * lda;
    for (int64_t i = 0; i < m; ++i) col[i] += sy * x[i];
  }
}

void trmv_unblocked(bool lower, bool trans, bool unit, int64_t n,
                    const double* a, int64_t lda, double* x) {
  if (n <= 0) return;
  if (!trans) {
    if (lower) {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double xj = x[j];
        const double* aj = a + j * lda;
        for (int64_t i = j + 1; i < n; ++i) x[i] += aj[i] * xj;
        if (!unit) x[j] = aj[j] * xj;
      }
    } else {
      for (int64_t j = 0; j < n; ++j) {
        const double xj = x[j];
        const double* aj = a + j * lda;
        for (int64_t i = 0; i < j; ++i) x[i] += aj[i] * xj;
        if (!unit) x[j] = aj[j] * xj;
      }
    }
  } else {
    if (lower) {
      for (int64_t j = 0; j < n; ++j) {
        const double* aj = a + j * lda;
        double s = unit ? x[j] : (aj[j] * x[j]);
        for (int64_t i = j + 1; i < n; ++i) s += aj[i] * x[i];
        x[j] = s;
      }
    } else {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        double s = unit ? x[j] : (aj[j] * x[j]);
        for (int64_t i = 0; i < j; ++i) s += aj[i] * x[i];
        x[j] = s;
      }
    }
  }
}

void trmv_rec(const MicroKernels* mk, bool lower, bool trans, bool unit,
              int64_t n, const double* a, int64_t lda, double* x) {
  constexpr int64_t kBase = 48;
  if (n <= kBase) {
    trmv_unblocked(lower, trans, unit, n, a, lda, x);
    return;
  }
  const int64_t k1 = ((n / 2) + 7) & ~int64_t{7};
  const int64_t n1 = (k1 >= n) ? (n / 2) : k1;
  const int64_t n2 = n - n1;
  const double* a00 = a;
  const double* a10 = a + n1;
  const double* a01 = a + n1 * lda;
  const double* a11 = a + n1 + n1 * lda;
  double* x0 = x;
  double* x1 = x + n1;
  if (!trans && lower) {
    trmv_rec(mk, true, false, unit, n2, a11, lda, x1);
    gemv_impl(mk, false, n2, n1, 1.0, a10, lda, x0, 1.0, x1);
    trmv_rec(mk, true, false, unit, n1, a00, lda, x0);
  } else if (trans && lower) {
    trmv_rec(mk, true, true, unit, n1, a00, lda, x0);
    gemv_impl(mk, true, n2, n1, 1.0, a10, lda, x1, 1.0, x0);
    trmv_rec(mk, true, true, unit, n2, a11, lda, x1);
  } else if (!trans && !lower) {
    trmv_rec(mk, false, false, unit, n1, a00, lda, x0);
    gemv_impl(mk, false, n1, n2, 1.0, a01, lda, x1, 1.0, x0);
    trmv_rec(mk, false, false, unit, n2, a11, lda, x1);
  } else {
    trmv_rec(mk, false, true, unit, n2, a11, lda, x1);
    gemv_impl(mk, true, n1, n2, 1.0, a01, lda, x0, 1.0, x1);
    trmv_rec(mk, false, true, unit, n1, a00, lda, x0);
  }
}

void trsv_unblocked(bool lower, bool trans, bool unit, int64_t n,
                    const double* a, int64_t lda, double* x) {
  if (n <= 0) return;
  auto div_exact = [](double num, double diag) noexcept -> double {
    double inv_d = 0.0;
    if (safe_reciprocal(diag, &inv_d))
      return div_with_reciprocal(num, diag, inv_d);
    return num / diag;  // preserves exact IEEE 0/0 -> NaN & Inf
  };
  if (!trans) {
    if (lower) {
      for (int64_t j = 0; j < n; ++j) {
        const double* aj = a + j * lda;
        const double xj = unit ? x[j] : div_exact(x[j], aj[j]);
        x[j] = xj;
        for (int64_t i = j + 1; i < n; ++i) x[i] -= aj[i] * xj;
      }
    } else {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        const double xj = unit ? x[j] : div_exact(x[j], aj[j]);
        x[j] = xj;
        for (int64_t i = 0; i < j; ++i) x[i] -= aj[i] * xj;
      }
    }
  } else {
    if (lower) {
      for (int64_t j = n - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        double s = x[j];
        for (int64_t i = j + 1; i < n; ++i) s -= aj[i] * x[i];
        x[j] = unit ? s : div_exact(s, aj[j]);
      }
    } else {
      for (int64_t j = 0; j < n; ++j) {
        const double* aj = a + j * lda;
        double s = x[j];
        for (int64_t i = 0; i < j; ++i) s -= aj[i] * x[i];
        x[j] = unit ? s : div_exact(s, aj[j]);
      }
    }
  }
}

void trsv_rec(const MicroKernels* mk, bool lower, bool trans, bool unit,
              int64_t n, const double* a, int64_t lda, double* x) {
  constexpr int64_t kBase = 48;
  if (n <= kBase) {
    trsv_unblocked(lower, trans, unit, n, a, lda, x);
    return;
  }
  const int64_t k1 = ((n / 2) + 7) & ~int64_t{7};
  const int64_t n1 = (k1 >= n) ? (n / 2) : k1;
  const int64_t n2 = n - n1;
  const double* a00 = a;
  const double* a10 = a + n1;
  const double* a01 = a + n1 * lda;
  const double* a11 = a + n1 + n1 * lda;
  double* x0 = x;
  double* x1 = x + n1;
  if (!trans && lower) {
    trsv_rec(mk, true, false, unit, n1, a00, lda, x0);
    gemv_impl(mk, false, n2, n1, -1.0, a10, lda, x0, 1.0, x1);
    trsv_rec(mk, true, false, unit, n2, a11, lda, x1);
  } else if (trans && lower) {
    trsv_rec(mk, true, true, unit, n2, a11, lda, x1);
    gemv_impl(mk, true, n2, n1, -1.0, a10, lda, x1, 1.0, x0);
    trsv_rec(mk, true, true, unit, n1, a00, lda, x0);
  } else if (!trans && !lower) {
    trsv_rec(mk, false, false, unit, n2, a11, lda, x1);
    gemv_impl(mk, false, n1, n2, -1.0, a01, lda, x1, 1.0, x0);
    trsv_rec(mk, false, false, unit, n1, a00, lda, x0);
  } else {
    trsv_rec(mk, false, true, unit, n1, a00, lda, x0);
    gemv_impl(mk, true, n1, n2, -1.0, a01, lda, x0, 1.0, x1);
    trsv_rec(mk, false, true, unit, n2, a11, lda, x1);
  }
}

template <int64_t N>
void trmm_left_thin(bool lower, bool trans, bool unit, int64_t m, double alpha,
                    const double* a, int64_t lda, double* b, int64_t ldb) {
  double* bcol[N];
  for (int64_t c = 0; c < N; ++c) bcol[c] = b + c * ldb;
  if (!trans) {
    if (lower) {
      for (int64_t j = m - 1; j >= 0; --j) {
        const double* aj = a + j * lda;
        double bj[N];
        for (int64_t c = 0; c < N; ++c) bj[c] = bcol[c][j];
        const double d = unit ? 1.0 : aj[j];
        for (int64_t c = 0; c < N; ++c) bcol[c][j] = bj[c] * d;
        for (int64_t i = j + 1; i < m; ++i) {
          const double aij = aj[i];
          for (int64_t c = 0; c < N; ++c) bcol[c][i] += aij * bj[c];
        }
      }
    } else {
      for (int64_t j = 0; j < m; ++j) {
        const double* aj = a + j * lda;
        double bj[N];
        for (int64_t c = 0; c < N; ++c) bj[c] = bcol[c][j];
        for (int64_t i = 0; i < j; ++i) {
          const double aij = aj[i];
          for (int64_t c = 0; c < N; ++c) bcol[c][i] += aij * bj[c];
        }
        const double d = unit ? 1.0 : aj[j];
        for (int64_t c = 0; c < N; ++c) bcol[c][j] = bj[c] * d;
      }
    }
    if (alpha != 1.0) {
      for (int64_t c = 0; c < N; ++c)
        for (int64_t i = 0; i < m; ++i) bcol[c][i] *= alpha;
    }
  } else {
    if (lower) {
      for (int64_t i = 0; i < m; ++i) {
        const double* ai = a + i * lda;
        double s0[N], s1[N];
        const double d = unit ? 1.0 : ai[i];
        for (int64_t c = 0; c < N; ++c) {
          s0[c] = d * bcol[c][i];
          s1[c] = 0.0;
        }
        int64_t k = i + 1;
        for (; k + 1 < m; k += 2) {
          const double a0 = ai[k], a1 = ai[k + 1];
          for (int64_t c = 0; c < N; ++c) {
            s0[c] += a0 * bcol[c][k];
            s1[c] += a1 * bcol[c][k + 1];
          }
        }
        for (; k < m; ++k) {
          const double ak = ai[k];
          for (int64_t c = 0; c < N; ++c) s0[c] += ak * bcol[c][k];
        }
        for (int64_t c = 0; c < N; ++c) {
          const double v = s0[c] + s1[c];
          bcol[c][i] = (alpha != 1.0) ? alpha * v : v;
        }
      }
    } else {
      for (int64_t i = m - 1; i >= 0; --i) {
        const double* ai = a + i * lda;
        double s0[N], s1[N];
        const double d = unit ? 1.0 : ai[i];
        for (int64_t c = 0; c < N; ++c) {
          s0[c] = d * bcol[c][i];
          s1[c] = 0.0;
        }
        int64_t k = 0;
        for (; k + 1 < i; k += 2) {
          const double a0 = ai[k], a1 = ai[k + 1];
          for (int64_t c = 0; c < N; ++c) {
            s0[c] += a0 * bcol[c][k];
            s1[c] += a1 * bcol[c][k + 1];
          }
        }
        for (; k < i; ++k) {
          const double ak = ai[k];
          for (int64_t c = 0; c < N; ++c) s0[c] += ak * bcol[c][k];
        }
        for (int64_t c = 0; c < N; ++c) {
          const double v = s0[c] + s1[c];
          bcol[c][i] = (alpha != 1.0) ? alpha * v : v;
        }
      }
    }
  }
}

void trmm_unblocked(bool left, bool lower, bool trans, bool unit, int64_t m,
                    int64_t n, double alpha, const double* a, int64_t lda,
                    double* b, int64_t ldb) {
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    scale_matrix(m, n, 0.0, b, ldb);
    return;
  }
  if (left) {
    if (n == 2) {
      trmm_left_thin<2>(lower, trans, unit, m, alpha, a, lda, b, ldb);
      return;
    }
    if (n == 3) {
      trmm_left_thin<3>(lower, trans, unit, m, alpha, a, lda, b, ldb);
      return;
    }
    for (int64_t j = 0; j < n; ++j) {
      double* bj = b + j * ldb;
      trmv_unblocked(lower, trans, unit, m, a, lda, bj);
      if (alpha != 1.0) {
        for (int64_t i = 0; i < m; ++i) bj[i] *= alpha;
      }
    }
  } else {
    if (!trans) {
      if (lower) {
        for (int64_t j = 0; j < n; ++j) {
          double* bj = b + j * ldb;
          const double d = unit ? alpha : (alpha * a[j + j * lda]);
          for (int64_t i = 0; i < m; ++i) bj[i] *= d;
          for (int64_t k = j + 1; k < n; ++k) {
            const double akj = alpha * a[k + j * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] += akj * bk[i];
          }
        }
      } else {
        for (int64_t j = n - 1; j >= 0; --j) {
          double* bj = b + j * ldb;
          const double d = unit ? alpha : (alpha * a[j + j * lda]);
          for (int64_t i = 0; i < m; ++i) bj[i] *= d;
          for (int64_t k = 0; k < j; ++k) {
            const double akj = alpha * a[k + j * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] += akj * bk[i];
          }
        }
      }
    } else {
      if (lower) {
        for (int64_t j = n - 1; j >= 0; --j) {
          double* bj = b + j * ldb;
          const double d = unit ? alpha : (alpha * a[j + j * lda]);
          for (int64_t i = 0; i < m; ++i) bj[i] *= d;
          for (int64_t k = 0; k < j; ++k) {
            const double ajk = alpha * a[j + k * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] += ajk * bk[i];
          }
        }
      } else {
        for (int64_t j = 0; j < n; ++j) {
          double* bj = b + j * ldb;
          const double d = unit ? alpha : (alpha * a[j + j * lda]);
          for (int64_t i = 0; i < m; ++i) bj[i] *= d;
          for (int64_t k = j + 1; k < n; ++k) {
            const double ajk = alpha * a[j + k * lda];
            const double* bk = b + k * ldb;
            for (int64_t i = 0; i < m; ++i) bj[i] += ajk * bk[i];
          }
        }
      }
    }
  }
}

void trmm_rec(const MicroKernels* mk, bool left, bool lower, bool trans,
              bool unit, int64_t m, int64_t n, double alpha, const double* a,
              int64_t lda, double* b, int64_t ldb) {
  constexpr int64_t kBase = 24;
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    scale_matrix(m, n, 0.0, b, ldb);
    return;
  }
  const int64_t d = left ? m : n;
  if (d <= kBase || (left && (n == 2 || n == 3))) {
    trmm_unblocked(left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
    return;
  }
  const int64_t k1 = ((d / 2) + 7) & ~int64_t{7};
  const int64_t d1 = (k1 >= d) ? (d / 2) : k1;
  const int64_t d2 = d - d1;
  const double* a00 = a;
  const double* a10 = a + d1;
  const double* a01 = a + d1 * lda;
  const double* a11 = a + d1 + d1 * lda;
  if (left) {
    double* b0 = b;
    double* b1 = b + d1;
    if (!trans && lower) {
      trmm_rec(mk, true, true, false, unit, d2, n, alpha, a11, lda, b1, ldb);
      gemm_impl(mk, false, false, d2, n, d1, alpha, a10, lda, b0, ldb, 1.0, b1,
                ldb);
      trmm_rec(mk, true, true, false, unit, d1, n, alpha, a00, lda, b0, ldb);
    } else if (trans && lower) {
      trmm_rec(mk, true, true, true, unit, d1, n, alpha, a00, lda, b0, ldb);
      gemm_impl(mk, true, false, d1, n, d2, alpha, a10, lda, b1, ldb, 1.0, b0,
                ldb);
      trmm_rec(mk, true, true, true, unit, d2, n, alpha, a11, lda, b1, ldb);
    } else if (!trans && !lower) {
      trmm_rec(mk, true, false, false, unit, d1, n, alpha, a00, lda, b0, ldb);
      gemm_impl(mk, false, false, d1, n, d2, alpha, a01, lda, b1, ldb, 1.0, b0,
                ldb);
      trmm_rec(mk, true, false, false, unit, d2, n, alpha, a11, lda, b1, ldb);
    } else {
      trmm_rec(mk, true, false, true, unit, d2, n, alpha, a11, lda, b1, ldb);
      gemm_impl(mk, true, false, d2, n, d1, alpha, a01, lda, b0, ldb, 1.0, b1,
                ldb);
      trmm_rec(mk, true, false, true, unit, d1, n, alpha, a00, lda, b0, ldb);
    }
  } else {
    double* b0 = b;
    double* b1 = b + d1 * ldb;
    if (!trans && lower) {
      trmm_rec(mk, false, true, false, unit, m, d1, alpha, a00, lda, b0, ldb);
      gemm_impl(mk, false, false, m, d1, d2, alpha, b1, ldb, a10, lda, 1.0, b0,
                ldb);
      trmm_rec(mk, false, true, false, unit, m, d2, alpha, a11, lda, b1, ldb);
    } else if (trans && lower) {
      trmm_rec(mk, false, true, true, unit, m, d2, alpha, a11, lda, b1, ldb);
      gemm_impl(mk, false, true, m, d2, d1, alpha, b0, ldb, a10, lda, 1.0, b1,
                ldb);
      trmm_rec(mk, false, true, true, unit, m, d1, alpha, a00, lda, b0, ldb);
    } else if (!trans && !lower) {
      trmm_rec(mk, false, false, false, unit, m, d2, alpha, a11, lda, b1, ldb);
      gemm_impl(mk, false, false, m, d2, d1, alpha, b0, ldb, a01, lda, 1.0, b1,
                ldb);
      trmm_rec(mk, false, false, false, unit, m, d1, alpha, a00, lda, b0, ldb);
    } else {
      trmm_rec(mk, false, false, true, unit, m, d1, alpha, a00, lda, b0, ldb);
      gemm_impl(mk, false, true, m, d1, d2, alpha, b1, ldb, a01, lda, 1.0, b0,
                ldb);
      trmm_rec(mk, false, false, true, unit, m, d2, alpha, a11, lda, b1, ldb);
    }
  }
}

void syrk_impl(const MicroKernels* mk, bool lower, bool trans, int64_t n,
               int64_t k, double alpha, const double* a, int64_t lda,
               double beta, double* c, int64_t ldc) {
  if (n <= 0) return;
  if (k <= 0 || alpha == 0.0) {
    scale_triangle(lower, n, beta, c, ldc);
    return;
  }
  const int64_t mr = mk->info.mr;
  const int64_t nr = mk->info.nr;
  const int64_t kc_max = std::min(kKc, k);
  const int64_t mc_max = std::min(kMc, ((n + mr - 1) / mr) * mr);

  AlignedScratch<kStackPackDoubles> a_buf(static_cast<size_t>(mc_max * kc_max));
  AlignedScratch<kStackPackDoubles> b_buf(
      static_cast<size_t>(kc_max * ((n + nr - 1) / nr) * nr));
  double* a_pack = a_buf.get();
  double* b_pack = b_buf.get();
  alignas(64) double c_tmp[kMaxMr * kMaxNr];

  // For SYRK, op(A) * op(A)^T: lhs uses trans_a = trans, rhs uses trans_b =
  // !trans.
  const bool trans_a = trans;
  const bool trans_b = !trans;
  const double ab_one[2] = {alpha, 0.0};

  for (int64_t pc = 0; pc < k; pc += kc_max) {
    const int64_t kc = std::min(kc_max, k - pc);
    const double beta_p = (pc == 0) ? beta : 1.0;
    const bool b_zero = (beta_p == 0.0);
    const double ab[2] = {alpha, beta_p};
    const GebpFn micro = b_zero ? mk->beta0 : mk->betagen;

    const double* b_ptr = trans_b ? (a + pc * lda) : (a + pc);
    pack_panel(trans_b, n, kc, b_ptr, lda, nr, b_pack);

    for (int64_t ic = 0; ic < n; ic += mc_max) {
      const int64_t mc = std::min(mc_max, n - ic);
      const double* a_ptr = trans_a ? (a + pc + ic * lda) : (a + ic + pc * lda);
      pack_panel(!trans_a, mc, kc, a_ptr, lda, mr, a_pack);

      for (int64_t jr = 0; jr < n; jr += nr) {
        const int64_t jb = std::min(nr, n - jr);
        if (lower && jr >= ic + mc) continue;
        if (!lower && jr + jb <= ic) continue;
        const double* bp = b_pack + jr * kc;
        for (int64_t ir = 0; ir < mc; ir += mr) {
          const int64_t row0 = ic + ir;
          const int64_t ib = std::min(mr, mc - ir);
          if (lower && row0 + ib <= jr) continue;
          if (!lower && row0 >= jr + jb) continue;

          const double* ap = a_pack + ir * kc;
          double* cp = c + row0 + jr * ldc;
          const bool strictly_in =
              lower ? (row0 >= jr + jb - 1) : (row0 + ib - 1 <= jr);
          if (ib == mr && jb == nr && strictly_in) {
            call_entry(micro, kc, ap, bp, cp, ldc, ab);
          } else {
            call_entry(mk->beta0, kc, ap, bp, c_tmp, mr, ab_one);
            for (int64_t jj = 0; jj < jb; ++jj) {
              const int64_t col = jr + jj;
              for (int64_t ii = 0; ii < ib; ++ii) {
                const int64_t row = row0 + ii;
                if (lower ? (row >= col) : (row <= col)) {
                  const double v = c_tmp[ii + jj * mr];
                  cp[ii + jj * ldc] =
                      b_zero ? v : (v + beta_p * cp[ii + jj * ldc]);
                }
              }
            }
          }
        }
      }
    }
  }
}

int potrf_lower_unblocked(int64_t n, double* a, int64_t lda) {
  if (n < 16) {
    for (int64_t j = 0; j < n; ++j) {
      double s = a[j + j * lda];
      for (int64_t k = 0; k < j; ++k) {
        const double ljk = a[j + k * lda];
        s -= ljk * ljk;
      }
      if (!(s > 0.0)) return static_cast<int>(j + 1);
      const double d = std::sqrt(s);
      a[j + j * lda] = d;
      double inv_d = 0.0;
      const bool use_inv = safe_reciprocal(d, &inv_d);
      for (int64_t i = j + 1; i < n; ++i) {
        double t = a[i + j * lda];
        for (int64_t k = 0; k < j; ++k) t -= a[i + k * lda] * a[j + k * lda];
        a[i + j * lda] = use_inv ? div_with_reciprocal(t, d, inv_d) : (t / d);
      }
    }
    return 0;
  }
  // Left-looking unit-stride k-outer/i-inner update with 4-way k unrolling so
  // column-major panels stream sequentially instead of doing strided dot
  // products.
  for (int64_t j = 0; j < n; ++j) {
    double s = a[j + j * lda];
    for (int64_t k = 0; k < j; ++k) {
      const double ljk = a[j + k * lda];
      s -= ljk * ljk;
    }
    if (!(s > 0.0)) return static_cast<int>(j + 1);
    const double d = std::sqrt(s);
    a[j + j * lda] = d;
    if (j + 1 >= n) continue;
    double* col_j = a + j * lda;
    int64_t k = 0;
    for (; k + 3 < j; k += 4) {
      const double l0 = a[j + (k + 0) * lda];
      const double l1 = a[j + (k + 1) * lda];
      const double l2 = a[j + (k + 2) * lda];
      const double l3 = a[j + (k + 3) * lda];
      const double* c0 = a + (k + 0) * lda;
      const double* c1 = a + (k + 1) * lda;
      const double* c2 = a + (k + 2) * lda;
      const double* c3 = a + (k + 3) * lda;
      for (int64_t i = j + 1; i < n; ++i)
        col_j[i] -= (c0[i] * l0 + c1[i] * l1) + (c2[i] * l2 + c3[i] * l3);
    }
    for (; k < j; ++k) {
      const double ljk = a[j + k * lda];
      const double* col_k = a + k * lda;
      for (int64_t i = j + 1; i < n; ++i) col_j[i] -= col_k[i] * ljk;
    }
    double inv_d = 0.0;
    if (safe_reciprocal(d, &inv_d)) {
      for (int64_t i = j + 1; i < n; ++i)
        col_j[i] = div_with_reciprocal(col_j[i], d, inv_d);
    } else {
      for (int64_t i = j + 1; i < n; ++i) col_j[i] /= d;
    }
  }
  return 0;
}

// ---- Blocked Householder QR helpers (compact WY) ---------------------------
void larfg(int64_t n, double* alpha, double* x, int64_t incx, double* tau) {
  if (n <= 1) {
    *tau = 0.0;
    return;
  }
  double x_max = 0.0;
  bool nonfinite = false;
  for (int64_t i = 0; i < n - 1; ++i) {
    const double ax = std::abs(x[i * incx]);
    if (!std::isfinite(ax)) nonfinite = true;
    if (ax > x_max) x_max = ax;
  }
  if (!nonfinite && x_max == 0.0) {
    *tau = 0.0;
    return;
  }
  const double a0 = *alpha;
  const double scale = std::max(std::abs(a0), x_max);
  if (nonfinite || !std::isfinite(scale) || scale == 0.0) {
    double xnorm_sq = 0.0;
    for (int64_t i = 0; i < n - 1; ++i) {
      const double xi = x[i * incx];
      xnorm_sq += xi * xi;
    }
    const double beta = -std::copysign(std::hypot(a0, std::sqrt(xnorm_sq)), a0);
    *tau = (beta - a0) / beta;
    const double denom = a0 - beta;
    for (int64_t i = 0; i < n - 1; ++i) x[i * incx] /= denom;
    *alpha = beta;
    return;
  }
  // Divide directly by scale (not * 1/scale) so subnormals like 1e-315 work
  // without reciprocal overflow, and huge inputs like 1e200 never overflow.
  const double sa = a0 / scale;
  double ssq = 0.0;
  for (int64_t i = 0; i < n - 1; ++i) {
    const double t = x[i * incx] / scale;
    ssq += t * t;
  }
  if (ssq == 0.0 && x_max > 0.0) {
    // Extreme dynamic range (|a0| >> x_max): rescale x by x_max, then keep
    // beta, tau, and denom scaled by `scale` so large |a0| (e.g. 1e308) cannot
    // overflow beta - a0 or a0 - beta.
    double xssq = 0.0;
    for (int64_t i = 0; i < n - 1; ++i) {
      const double t = x[i * incx] / x_max;
      xssq += t * t;
    }
    const double sxnorm = (std::sqrt(xssq) * x_max) / scale;
    const double sbeta = -std::copysign(std::hypot(sa, sxnorm), a0);
    *tau = (sbeta - sa) / sbeta;
    const double sdenom = sa - sbeta;
    for (int64_t i = 0; i < n - 1; ++i) {
      x[i * incx] = (x[i * incx] / scale) / sdenom;
    }
    *alpha = sbeta * scale;
    return;
  }
  const double sbeta = -std::copysign(std::sqrt(sa * sa + ssq), a0);
  *tau = (sbeta - sa) / sbeta;
  const double sdenom = sa - sbeta;
  for (int64_t i = 0; i < n - 1; ++i) {
    x[i * incx] = (x[i * incx] / scale) / sdenom;
  }
  *alpha = sbeta * scale;
}

void geqr2(int64_t m, int64_t n, double* a, int64_t lda, double* tau) {
  const int64_t k = std::min(m, n);
  for (int64_t i = 0; i < k; ++i) {
    double* aii = a + i + i * lda;
    double* v = (i + 1 < m) ? (aii + 1) : aii;
    larfg(m - i, aii, v, 1, &tau[i]);
    if (i + 1 < n && tau[i] != 0.0) {
      const double saved = *aii;
      *aii = 1.0;
      for (int64_t j = i + 1; j < n; ++j) {
        double* col = a + i + j * lda;
        double dot = 0.0;
        for (int64_t r = 0; r < m - i; ++r) dot += aii[r] * col[r];
        const double s = tau[i] * dot;
        for (int64_t r = 0; r < m - i; ++r) col[r] -= s * aii[r];
      }
      *aii = saved;
    }
  }
}

// Forward columnwise compact WY T matrix (jb x jb, upper triangular).
void larft_forward(int64_t m, int64_t jb, const double* v, int64_t ldv,
                   const double* tau, double* t, int64_t ldt) {
  for (int64_t j = 0; j < jb; ++j) {
    double* tj = t + j * ldt;
    for (int64_t i = 0; i < jb; ++i) tj[i] = 0.0;
    if (tau[j] == 0.0) continue;
    // z[0..j-1] = -tau[j] * V[:, 0..j-1]^T * v_j (unit diagonal at row j)
    for (int64_t i = 0; i < j; ++i) {
      double dot = v[j + i * ldv];  // implicit 1 at v_j[j]
      for (int64_t r = j + 1; r < m; ++r)
        dot += v[r + i * ldv] * v[r + j * ldv];
      tj[i] = -tau[j] * dot;
    }
    // tj[0..j-1] = T[0..j-1, 0..j-1] * tj[0..j-1] (upper triangular)
    for (int64_t i = 0; i < j; ++i) {
      const double zi = tj[i];
      double s = t[i + i * ldt] * zi;
      for (int64_t c = i + 1; c < j; ++c) s += t[i + c * ldt] * tj[c];
      tj[i] = s;
    }
    tj[j] = tau[j];
  }
}

// Apply block reflector from the left to C (rm x rn):
//   trans=false: H   * C = (I - V * T   * V^T) * C
//   trans=true:  H^T * C = (I - V * T^T * V^T) * C
// V is rm x jb unit lower trapezoidal (implicit 1 on diagonal).
void larfb_left(const MicroKernels* mk, bool trans, int64_t rm, int64_t rn,
                int64_t jb, const double* v, int64_t ldv, const double* t,
                int64_t ldt, double* c, int64_t ldc, double* work) {
  if (rm <= 0 || rn <= 0 || jb <= 0) return;
  // When every reflector in the block has tau == 0, T is identically zero and
  // the block reflector is the identity; skip the trailing GEMMs so an Inf in
  // C is never multiplied by 0 to produce NaN.
  if (!has_nonzero_tau(t, jb, ldt + 1)) return;
  // work is rn x jb column-major: W = C^T * V
  // Step 1: W = C1^T (copy jb x rn top of C transposed into rn x jb)
  for (int64_t col = 0; col < jb; ++col) {
    double* wc = work + col * rn;
    for (int64_t r = 0; r < rn; ++r) wc[r] = c[col + r * ldc];
  }
  // Step 2: W = W * V1 (V1 is jb x jb unit lower)
  for (int64_t j = 0; j < jb; ++j) {
    double* wj = work + j * rn;
    for (int64_t k = j + 1; k < jb; ++k) {
      const double vkj = v[k + j * ldv];
      const double* wk = work + k * rn;
      for (int64_t r = 0; r < rn; ++r) wj[r] += vkj * wk[r];
    }
  }
  // Step 3: W += C2^T * V2
  if (rm > jb) {
    gemm_impl(mk, true, false, rn, jb, rm - jb, 1.0, c + jb, ldc, v + jb, ldv,
              1.0, work, rn);
  }
  // Step 4: apply T (for H^T: W <- W * T; for H: W <- W * T^T)
  // Upper triangular T (jb x jb).
  if (trans) {
    // H^T: W <- W * T  =>  W[:, j] = sum_{k=0..j} W[:, k] * T[k, j]
    for (int64_t j = jb - 1; j >= 0; --j) {
      double* wj = work + j * rn;
      const double tjj = t[j + j * ldt];
      for (int64_t r = 0; r < rn; ++r) wj[r] *= tjj;
      for (int64_t k = 0; k < j; ++k) {
        const double tkj = t[k + j * ldt];
        const double* wk = work + k * rn;
        for (int64_t r = 0; r < rn; ++r) wj[r] += tkj * wk[r];
      }
    }
  } else {
    // H: W <- W * T^T  =>  W[:, j] = sum_{k=j..jb-1} W[:, k] * T[j, k]
    for (int64_t j = 0; j < jb; ++j) {
      double* wj = work + j * rn;
      const double tjj = t[j + j * ldt];
      for (int64_t r = 0; r < rn; ++r) wj[r] *= tjj;
      for (int64_t k = j + 1; k < jb; ++k) {
        const double tjk = t[j + k * ldt];
        const double* wk = work + k * rn;
        for (int64_t r = 0; r < rn; ++r) wj[r] += tjk * wk[r];
      }
    }
  }
  // Step 5: C2 -= V2 * W^T
  if (rm > jb) {
    gemm_impl(mk, false, true, rm - jb, rn, jb, -1.0, v + jb, ldv, work, rn,
              1.0, c + jb, ldc);
  }
  // Step 6: W <- W * V1^T (V1 is jb x jb unit lower)
  for (int64_t j = jb - 1; j >= 0; --j) {
    double* wj = work + j * rn;
    for (int64_t k = 0; k < j; ++k) {
      const double vjk = v[j + k * ldv];
      const double* wk = work + k * rn;
      for (int64_t r = 0; r < rn; ++r) wj[r] += vjk * wk[r];
    }
  }
  // Step 7: C1 -= W^T
  for (int64_t col = 0; col < jb; ++col) {
    const double* wc = work + col * rn;
    for (int64_t r = 0; r < rn; ++r) c[col + r * ldc] -= wc[r];
  }
}

// Apply block reflector from the right to C (rm x rn):
//   trans=false: C * H   = C * (I - V * T   * V^T)
//   trans=true:  C * H^T = C * (I - V * T^T * V^T)
// V is rn x jb unit lower trapezoidal (implicit 1 on diagonal).
void larfb_right(const MicroKernels* mk, bool trans, int64_t rm, int64_t rn,
                 int64_t jb, const double* v, int64_t ldv, const double* t,
                 int64_t ldt, double* c, int64_t ldc, double* work) {
  if (rm <= 0 || rn <= 0 || jb <= 0) return;
  if (!has_nonzero_tau(t, jb, ldt + 1)) return;
  // work is rm x jb column-major: W = C * V
  // Step 1: W = C1
  for (int64_t col = 0; col < jb; ++col) {
    std::memcpy(work + col * rm, c + col * ldc,
                static_cast<size_t>(rm) * sizeof(double));
  }
  // Step 2: W = W * V1 (V1 is jb x jb unit lower)
  for (int64_t j = 0; j < jb; ++j) {
    double* wj = work + j * rm;
    for (int64_t k = j + 1; k < jb; ++k) {
      const double vkj = v[k + j * ldv];
      const double* wk = work + k * rm;
      for (int64_t r = 0; r < rm; ++r) wj[r] += vkj * wk[r];
    }
  }
  // Step 3: W += C2 * V2
  if (rn > jb) {
    gemm_impl(mk, false, false, rm, jb, rn - jb, 1.0, c + jb * ldc, ldc, v + jb,
              ldv, 1.0, work, rm);
  }
  // Step 4: apply T (for H: W <- W * T; for H^T: W <- W * T^T)
  if (!trans) {
    // H: W <- W * T (upper triangular)
    for (int64_t j = jb - 1; j >= 0; --j) {
      double* wj = work + j * rm;
      const double tjj = t[j + j * ldt];
      for (int64_t r = 0; r < rm; ++r) wj[r] *= tjj;
      for (int64_t k = 0; k < j; ++k) {
        const double tkj = t[k + j * ldt];
        const double* wk = work + k * rm;
        for (int64_t r = 0; r < rm; ++r) wj[r] += tkj * wk[r];
      }
    }
  } else {
    // H^T: W <- W * T^T
    for (int64_t j = 0; j < jb; ++j) {
      double* wj = work + j * rm;
      const double tjj = t[j + j * ldt];
      for (int64_t r = 0; r < rm; ++r) wj[r] *= tjj;
      for (int64_t k = j + 1; k < jb; ++k) {
        const double tjk = t[j + k * ldt];
        const double* wk = work + k * rm;
        for (int64_t r = 0; r < rm; ++r) wj[r] += tjk * wk[r];
      }
    }
  }
  // Step 5: C2 -= W * V2^T
  if (rn > jb) {
    gemm_impl(mk, false, true, rm, rn - jb, jb, -1.0, work, rm, v + jb, ldv,
              1.0, c + jb * ldc, ldc);
  }
  // Step 6: W <- W * V1^T (V1 is jb x jb unit lower)
  for (int64_t j = jb - 1; j >= 0; --j) {
    double* wj = work + j * rm;
    for (int64_t k = 0; k < j; ++k) {
      const double vjk = v[j + k * ldv];
      const double* wk = work + k * rm;
      for (int64_t r = 0; r < rm; ++r) wj[r] += vjk * wk[r];
    }
  }
  // Step 7: C1 -= W
  for (int64_t col = 0; col < jb; ++col) {
    const double* wc = work + col * rm;
    double* cc = c + col * ldc;
    for (int64_t r = 0; r < rm; ++r) cc[r] -= wc[r];
  }
}

void org2r(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
           const double* tau) {
  for (int64_t j = k; j < n; ++j) {
    for (int64_t i = 0; i < m; ++i) a[i + j * lda] = 0.0;
    if (j < m) a[j + j * lda] = 1.0;
  }
  for (int64_t i = k - 1; i >= 0; --i) {
    if (i < n - 1) {
      if (tau[i] != 0.0) {
        double* aii = a + i + i * lda;
        const double saved = *aii;
        *aii = 1.0;
        for (int64_t j = i + 1; j < n; ++j) {
          double* col = a + i + j * lda;
          double dot = 0.0;
          for (int64_t r = 0; r < m - i; ++r) dot += aii[r] * col[r];
          const double s = tau[i] * dot;
          for (int64_t r = 0; r < m - i; ++r) col[r] -= s * aii[r];
        }
        *aii = saved;
      }
    }
    if (i < m - 1) {
      for (int64_t r = i + 1; r < m; ++r) a[r + i * lda] *= -tau[i];
    }
    a[i + i * lda] = 1.0 - tau[i];
    for (int64_t r = 0; r < i; ++r) a[r + i * lda] = 0.0;
  }
}

#endif  // VECLIFT_BLAS_BACKEND

}  // namespace

const Thresholds& thresholds() noexcept {
  static const Thresholds t{};
  return t;
}

bool active() noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return get_kernels() != nullptr;
#else
  return false;
#endif
}

Info info() noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return Info{};
  return mk->info;
#else
  return Info{};
#endif
}

Info compile_info(const char* target_name, int mr, int nr) noexcept {
  try {
    mj::Target target;
    if (!mj::Target::from_name(target_name, target) ||
        target.isa == mj::Isa::Wasm)
      return Info{};
    if (mr <= 0 || nr <= 0) default_tile(target, &mr, &nr);
    if (mr <= 0 || nr <= 0 || (mr % target.f64_lanes()) != 0 || mr > kMaxMr ||
        nr > kMaxNr)
      return Info{};
    mj::Code c0, cg;
    std::string err;
    if (!build_gebp_kernel(target, mr, nr, true, c0, &err) ||
        !build_gebp_kernel(target, mr, nr, false, cg, &err)) {
      return Info{};
    }
    Info out{};
    out.available = true;
    out.mr = mr;
    out.nr = nr;
    out.lanes = target.f64_lanes();
    out.has_fma = target.has_fma;
    out.spills_beta0 = c0.spills;
    out.spills_betagen = cg.spills;
    out.code_bytes_beta0 = c0.bytes.size();
    out.code_bytes_betagen = cg.bytes.size();
    out.target_name = target.name();
    return out;
  } catch (...) {
    return Info{};
  }
}

bool use_gemm(int64_t m, int64_t n, int64_t k) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  const Thresholds& t = thresholds();
  if (m < t.gemm_min_dim || n < t.gemm_min_dim || k < t.gemm_min_dim)
    return false;
  // Overflow-safe check for m * n * k >= gemm_min_ops.
  if (m >= t.gemm_min_ops || n >= t.gemm_min_ops || k >= t.gemm_min_ops)
    return active();
  const int64_t mn = (n > t.gemm_min_ops / m) ? t.gemm_min_ops : (m * n);
  if (mn < t.gemm_min_ops && k < t.gemm_min_ops / mn) return false;
  return active();
#else
  (void)m, (void)n, (void)k;
  return false;
#endif
}

bool use_gemv(int64_t m, int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  const Thresholds& t = thresholds();
  return m >= t.gemv_min_rows && n >= t.gemv_min_cols && active();
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_ger(int64_t m, int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return m >= 16 && n >= 4 && active();
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_trmv(int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return n >= 16 && active();
#else
  (void)n;
  return false;
#endif
}

bool use_trsv(int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return n >= 16 && active();
#else
  (void)n;
  return false;
#endif
}

bool use_trmm(int64_t m, int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return m >= 8 && n >= 2 && active();
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_cholesky(int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return n >= thresholds().cholesky_min_n && active();
#else
  (void)n;
  return false;
#endif
}

bool use_qr(int64_t m, int64_t n) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return std::min(m, n) >= thresholds().qr_min_dim && active();
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_ormqr(int64_t m, int64_t n, int64_t k) noexcept {
#ifdef VECLIFT_BLAS_BACKEND
  return k >= 1 && m >= 1 && n >= 1 && active();
#else
  (void)m, (void)n, (void)k;
  return false;
#endif
}

bool gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (m <= 0 || n <= 0) {
    const int64_t y_len = trans ? n : m;
    if (y_len > 0) scale_matrix(y_len, 1, beta, y, 1);
    return true;
  }
  const int64_t x_len = trans ? m : n;
  const int64_t y_len = trans ? n : m;
  const int64_t a_span = (n - 1) * lda + m;
  if (buffers_overlap(y, y_len, x, x_len) ||
      buffers_overlap(y, y_len, a, a_span)) {
    AlignedScratch<256> tmp(static_cast<size_t>(y_len));
    if (beta != 0.0) {
      std::memcpy(tmp.get(), y, static_cast<size_t>(y_len) * sizeof(double));
    }
    gemv_impl(mk, trans, m, n, alpha, a, lda, x, beta, tmp.get());
    std::memcpy(y, tmp.get(), static_cast<size_t>(y_len) * sizeof(double));
    return true;
  }
  gemv_impl(mk, trans, m, n, alpha, a, lda, x, beta, y);
  return true;
#else
  (void)trans, (void)m, (void)n, (void)alpha, (void)a, (void)lda, (void)x;
  (void)beta, (void)y;
  return false;
#endif
}

bool ger(int64_t m, int64_t n, double alpha, const double* x, const double* y,
         double* a, int64_t lda) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (m <= 0 || n <= 0 || alpha == 0.0) return true;
  const int64_t a_span = (n - 1) * lda + m;
  const bool ox = buffers_overlap(a, a_span, x, m);
  const bool oy = buffers_overlap(a, a_span, y, n);
  if (ox || oy) {
    AlignedScratch<256> xb(static_cast<size_t>(ox ? m : 1));
    AlignedScratch<256> yb(static_cast<size_t>(oy ? n : 1));
    const double* xp = x;
    const double* yp = y;
    if (ox) {
      std::memcpy(xb.get(), x, static_cast<size_t>(m) * sizeof(double));
      xp = xb.get();
    }
    if (oy) {
      std::memcpy(yb.get(), y, static_cast<size_t>(n) * sizeof(double));
      yp = yb.get();
    }
    ger_impl(mk, m, n, alpha, xp, yp, a, lda);
    return true;
  }
  ger_impl(mk, m, n, alpha, x, y, a, lda);
  return true;
#else
  (void)m, (void)n, (void)alpha, (void)x, (void)y, (void)a, (void)lda;
  return false;
#endif
}

bool trmv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  trmv_rec(mk, lower, trans, unit, n, a, lda, x);
  return true;
#else
  (void)lower, (void)trans, (void)unit, (void)n, (void)a, (void)lda, (void)x;
  return false;
#endif
}

bool trsv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  trsv_rec(mk, lower, trans, unit, n, a, lda, x);
  return true;
#else
  (void)lower, (void)trans, (void)unit, (void)n, (void)a, (void)lda, (void)x;
  return false;
#endif
}

bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (m <= 0 || n <= 0) return true;
  if (k <= 0 || alpha == 0.0) {
    scale_matrix(m, n, beta, c, ldc);
    return true;
  }
  const int64_t c_span = (n - 1) * ldc + m;
  const int64_t a_span = matrix_span(trans_a, m, k, lda);
  const int64_t b_span = matrix_span(trans_b, k, n, ldb);
  if (buffers_overlap(c, c_span, a, a_span) ||
      buffers_overlap(c, c_span, b, b_span)) {
    std::vector<double> tmp(static_cast<size_t>(m * n));
    if (beta != 0.0) {
      for (int64_t j = 0; j < n; ++j)
        std::memcpy(tmp.data() + j * m, c + j * ldc,
                    static_cast<size_t>(m) * sizeof(double));
    }
    gemm_impl(mk, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta,
              tmp.data(), m);
    for (int64_t j = 0; j < n; ++j)
      std::memcpy(c + j * ldc, tmp.data() + j * m,
                  static_cast<size_t>(m) * sizeof(double));
    return true;
  }
  gemm_impl(mk, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  return true;
#else
  (void)trans_a, (void)trans_b, (void)m, (void)n, (void)k, (void)alpha;
  (void)a, (void)lda, (void)b, (void)ldb, (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

bool syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c, int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (n <= 0) return true;
  syrk_impl(mk, lower, trans, n, k, alpha, a, lda, beta, c, ldc);
  return true;
#else
  (void)lower, (void)trans, (void)n, (void)k, (void)alpha, (void)a, (void)lda;
  (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

bool trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  trsm_rec(mk, left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
  return true;
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)m, (void)n;
  (void)alpha, (void)a, (void)lda, (void)b, (void)ldb;
  return false;
#endif
}

bool trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  trmm_rec(mk, left, lower, trans, unit, m, n, alpha, a, lda, b, ldb);
  return true;
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)m, (void)n;
  (void)alpha, (void)a, (void)lda, (void)b, (void)ldb;
  return false;
#endif
}

bool symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  if (m <= 0 || n <= 0) return true;
  if (alpha == 0.0) {
    scale_matrix(m, n, beta, c, ldc);
    return true;
  }
  AlignedScratch<64 * 64> full_buf(static_cast<size_t>(m * m));
  double* sf = full_buf.get();
  for (int64_t j = 0; j < m; ++j) {
    sf[j + j * m] = s[j + j * lds];
    for (int64_t i = j + 1; i < m; ++i) {
      const double v = s[i + j * lds];
      sf[i + j * m] = v;
      sf[j + i * m] = v;
    }
  }
  gemm_impl(mk, false, false, m, n, m, alpha, sf, m, b, ldb, beta, c, ldc);
  return true;
#else
  (void)m, (void)n, (void)alpha, (void)s, (void)lds, (void)b, (void)ldb;
  (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

int potrf_lower(int64_t n, double* a, int64_t lda) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return -1;
  if (n <= 0) return 0;
  constexpr int64_t kNb = 32;
  if (n <= 64) return potrf_lower_unblocked(n, a, lda);

  for (int64_t j = 0; j < n; j += kNb) {
    const int64_t jb = std::min(kNb, n - j);
    const int info = potrf_lower_unblocked(jb, a + j + j * lda, lda);
    if (info != 0) return static_cast<int>(j) + info;
    if (j + jb < n) {
      const int64_t rem = n - (j + jb);
      trsm_rec(mk, /*left=*/false, /*lower=*/true, /*trans=*/true,
               /*unit=*/false, rem, jb, 1.0, a + j + j * lda, lda,
               a + (j + jb) + j * lda, lda);
      syrk_impl(mk, /*lower=*/true, /*trans=*/false, rem, jb, -1.0,
                a + (j + jb) + j * lda, lda, 1.0, a + (j + jb) + (j + jb) * lda,
                lda);
    }
  }
  return 0;
#else
  (void)n, (void)a, (void)lda;
  return -1;
#endif
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return -1;
  const int64_t k_min = std::min(m, n);
  if (k_min <= 0) return 0;
  constexpr int64_t kNb = 32;
  if (k_min <= kNb) {
    geqr2(m, n, a, lda, tau);
    return 0;
  }
  AlignedScratch<kNb * kNb> t_buf(static_cast<size_t>(kNb * kNb));
  AlignedScratch<kStackPackDoubles> w_buf(static_cast<size_t>(n * kNb));
  double* t_mat = t_buf.get();
  double* work = w_buf.get();
  for (int64_t j = 0; j < k_min; j += kNb) {
    const int64_t jb = std::min(kNb, k_min - j);
    geqr2(m - j, jb, a + j + j * lda, lda, tau + j);
    if (j + jb < n && has_nonzero_tau(tau + j, jb)) {
      larft_forward(m - j, jb, a + j + j * lda, lda, tau + j, t_mat, jb);
      larfb_left(mk, /*trans=*/true, m - j, n - (j + jb), jb, a + j + j * lda,
                 lda, t_mat, jb, a + j + (j + jb) * lda, lda, work);
    }
  }
  return 0;
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int orgqr(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
          const double* tau) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return -1;
  if (n <= 0 || m <= 0) return 0;
  if (k <= 0) {
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t i = 0; i < m; ++i) a[i + j * lda] = 0.0;
      if (j < m) a[j + j * lda] = 1.0;
    }
    return 0;
  }
  constexpr int64_t kNb = 32;
  if (k <= kNb) {
    org2r(m, n, k, a, lda, tau);
    return 0;
  }
  // Initialize columns [k, n) to identity columns.
  for (int64_t j = k; j < n; ++j) {
    for (int64_t i = 0; i < m; ++i) a[i + j * lda] = 0.0;
    if (j < m) a[j + j * lda] = 1.0;
  }
  AlignedScratch<kNb * kNb> t_buf(static_cast<size_t>(kNb * kNb));
  AlignedScratch<kStackPackDoubles> w_buf(static_cast<size_t>(n * kNb));
  double* t_mat = t_buf.get();
  double* work = w_buf.get();

  // Walk blocks backward from last panel down to 0.
  const int64_t last_j = ((k - 1) / kNb) * kNb;
  for (int64_t j = last_j; j >= 0; j -= kNb) {
    const int64_t jb = std::min(kNb, k - j);
    if (j + jb < n && has_nonzero_tau(tau + j, jb)) {
      larft_forward(m - j, jb, a + j + j * lda, lda, tau + j, t_mat, jb);
      larfb_left(mk, /*trans=*/false, m - j, n - (j + jb), jb, a + j + j * lda,
                 lda, t_mat, jb, a + j + (j + jb) * lda, lda, work);
    }
    org2r(m - j, jb, jb, a + j + j * lda, lda, tau + j);
    for (int64_t col = j; col < j + jb; ++col) {
      for (int64_t row = 0; row < j; ++row) a[row + col * lda] = 0.0;
    }
  }
  return 0;
#else
  (void)m, (void)n, (void)k, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return -1;
  if (m <= 0 || n <= 0 || k <= 0) return 0;
  const int64_t nq = left ? m : n;
  if (k > nq) return -1;
  constexpr int64_t kNb = 32;
  const int64_t work_rows = left ? n : m;
  AlignedScratch<kNb * kNb> t_buf(static_cast<size_t>(kNb * kNb));
  AlignedScratch<kStackPackDoubles> w_buf(static_cast<size_t>(work_rows * kNb));
  double* t_mat = t_buf.get();
  double* work = w_buf.get();

  // Block order:
  //   left  && !trans (Q * C):   backward (B_{last} ... B_0, trans=false)
  //   left  &&  trans (Q^T * C): forward  (B_0 ... B_{last}, trans=true)
  //  !left  && !trans (C * Q):   forward  (B_0 ... B_{last}, trans=false)
  //  !left  &&  trans (C * Q^T): backward (B_{last} ... B_0, trans=true)
  const bool forward = (left == trans);
  const int64_t last_j = ((k - 1) / kNb) * kNb;
  if (forward) {
    for (int64_t j = 0; j < k; j += kNb) {
      const int64_t jb = std::min(kNb, k - j);
      if (!has_nonzero_tau(tau + j, jb)) continue;
      if (has_any_zero_tau(tau + j, jb)) {
        orm2r_block(left, trans, nq, m, n, j, jb, a, lda, tau, c, ldc);
        continue;
      }
      larft_forward(nq - j, jb, a + j + j * lda, lda, tau + j, t_mat, jb);
      if (left) {
        larfb_left(mk, /*trans=*/true, m - j, n, jb, a + j + j * lda, lda,
                   t_mat, jb, c + j, ldc, work);
      } else {
        larfb_right(mk, /*trans=*/false, m, n - j, jb, a + j + j * lda, lda,
                    t_mat, jb, c + j * ldc, ldc, work);
      }
    }
  } else {
    for (int64_t j = last_j; j >= 0; j -= kNb) {
      const int64_t jb = std::min(kNb, k - j);
      if (!has_nonzero_tau(tau + j, jb)) continue;
      if (has_any_zero_tau(tau + j, jb)) {
        orm2r_block(left, trans, nq, m, n, j, jb, a, lda, tau, c, ldc);
        continue;
      }
      larft_forward(nq - j, jb, a + j + j * lda, lda, tau + j, t_mat, jb);
      if (left) {
        larfb_left(mk, /*trans=*/false, m - j, n, jb, a + j + j * lda, lda,
                   t_mat, jb, c + j, ldc, work);
      } else {
        larfb_right(mk, /*trans=*/true, m, n - j, jb, a + j + j * lda, lda,
                    t_mat, jb, c + j * ldc, ldc, work);
      }
    }
  }
  return 0;
#else
  (void)left, (void)trans, (void)m, (void)n, (void)k, (void)a, (void)lda;
  (void)tau, (void)c, (void)ldc;
  return -1;
#endif
}

}  // namespace blas
}  // namespace veclift
