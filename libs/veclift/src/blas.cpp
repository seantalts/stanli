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

struct MicroKernels {
  mj::OwnedExecSlab slab;
  GebpFn beta0 = nullptr;
  GebpFn betagen = nullptr;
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

    mj::Code codes[2];
    std::string err;
    if (!build_gebp_kernel(target, mr, nr, true, codes[0], &err) ||
        !build_gebp_kernel(target, mr, nr, false, codes[1], &err)) {
      return false;
    }
    if (!mk.slab.install(codes, 2, &err)) {
      return false;
    }
    mk.beta0 = mk.slab.entry_as<GebpFn>(0);
    mk.betagen = mk.slab.entry_as<GebpFn>(1);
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

void trmm_lower_left_unblocked(bool trans, int64_t m, int64_t n, double alpha,
                               const double* l, int64_t ldl, double* b,
                               int64_t ldb) {
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    scale_matrix(m, n, 0.0, b, ldb);
    return;
  }
  for (int64_t j = 0; j < n; ++j) {
    double* bj = b + j * ldb;
    if (!trans) {
      for (int64_t i = m - 1; i >= 0; --i) {
        double s = l[i + i * ldl] * bj[i];
        for (int64_t k = 0; k < i; ++k) s += l[i + k * ldl] * bj[k];
        bj[i] = alpha * s;
      }
    } else {
      for (int64_t i = 0; i < m; ++i) {
        double s = l[i + i * ldl] * bj[i];
        for (int64_t k = i + 1; k < m; ++k) s += l[k + i * ldl] * bj[k];
        bj[i] = alpha * s;
      }
    }
  }
}

void trmm_lower_left_rec(const MicroKernels* mk, bool trans, int64_t m,
                         int64_t n, double alpha, const double* l, int64_t ldl,
                         double* b, int64_t ldb) {
  constexpr int64_t kBase = 24;
  if (m <= 0 || n <= 0) return;
  if (alpha == 0.0) {
    scale_matrix(m, n, 0.0, b, ldb);
    return;
  }
  if (m <= kBase) {
    trmm_lower_left_unblocked(trans, m, n, alpha, l, ldl, b, ldb);
    return;
  }
  const int64_t k1 = ((m / 2) + 7) & ~int64_t{7};
  const int64_t m1 = (k1 >= m) ? (m / 2) : k1;
  const int64_t m2 = m - m1;
  const double* l00 = l;
  const double* l10 = l + m1;
  const double* l11 = l + m1 + m1 * ldl;
  double* b0 = b;
  double* b1 = b + m1;
  if (!trans) {
    trmm_lower_left_rec(mk, false, m2, n, alpha, l11, ldl, b1, ldb);
    gemm_impl(mk, false, false, m2, n, m1, alpha, l10, ldl, b0, ldb, 1.0, b1,
              ldb);
    trmm_lower_left_rec(mk, false, m1, n, alpha, l00, ldl, b0, ldb);
  } else {
    trmm_lower_left_rec(mk, true, m1, n, alpha, l00, ldl, b0, ldb);
    gemm_impl(mk, true, false, m1, n, m2, alpha, l10, ldl, b1, ldb, 1.0, b0,
              ldb);
    trmm_lower_left_rec(mk, true, m2, n, alpha, l11, ldl, b1, ldb);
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

bool trmm_lower_left(bool trans, int64_t m, int64_t n, double alpha,
                     const double* l, int64_t ldl, double* b, int64_t ldb) {
#ifdef VECLIFT_BLAS_BACKEND
  const MicroKernels* mk = get_kernels();
  if (!mk) return false;
  trmm_lower_left_rec(mk, trans, m, n, alpha, l, ldl, b, ldb);
  return true;
#else
  (void)trans, (void)m, (void)n, (void)alpha, (void)l, (void)ldl, (void)b;
  (void)ldb;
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

}  // namespace blas
}  // namespace veclift
