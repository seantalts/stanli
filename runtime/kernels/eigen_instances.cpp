// The one instantiation of the Eigen kernels that
// runtime/include/stanli/eigen_instances.hpp declares `extern template` in
// the other sources.
#define STANLI_EIGEN_INSTANCES_DEFINE
#include <stanli/avx2_dispatch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/eigen_instances.hpp>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#if defined(STANLI_HAS_JIT_BLAS) && !defined(__wasm__) &&                \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
     defined(_M_X64))
#define STANLI_SMALL_DGEMM_JIT 1
#include <veclift/cache.hpp>
#include <veclift/codegen.hpp>
#include <veclift/exec.hpp>
#include <veclift/ir.hpp>
#include <veclift/target.hpp>
#endif

#if defined(__GNUC__) && !defined(_MSC_VER)
namespace Eigen {
namespace internal {
#define STANLI_EIGEN_INSTANTIATE(...) template struct __VA_ARGS__;
STANLI_EIGEN_DOUBLE_INSTANCES(STANLI_EIGEN_INSTANTIATE)
#undef STANLI_EIGEN_INSTANTIATE
}  // namespace internal
STANLI_EIGEN_DOUBLE_FACTORIZATIONS(template)
}  // namespace Eigen
#endif

namespace stanli {

namespace {

struct StackGemmBlocking : Eigen::internal::level3_blocking<double, double> {
  StackGemmBlocking(double* a_buf, double* b_buf, Eigen::Index mc,
                    Eigen::Index nc, Eigen::Index kc) {
    m_blockA = a_buf;
    m_blockB = b_buf;
    m_mc = mc;
    m_nc = nc;
    m_kc = kc;
  }
};

// Computes out += alpha * op(a) * b where out is m x 1 (contiguous), op(a) is
// m x k, and b is k x 1 (contiguous if !trans_b or ldb == 1, else stride ldb).
void eigen_dgemv_into(double* out, int64_t m, int64_t k, const double* a,
                      int64_t lda, bool trans_a, const double* b, int64_t ldb,
                      bool trans_b, double alpha) {
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
  if (m >= 24 && k >= 16 && m * k >= 512 && !(trans_b && ldb != 1) &&
      avx2::available()) {
    avx2::dgemv_into(out, m, k, a, lda, trans_a, b, alpha);
    return;
  }
#endif
  using Eigen::ColMajor;
  using Eigen::Index;
  using Eigen::RowMajor;
  using Eigen::internal::const_blas_data_mapper;
  using Eigen::internal::general_matrix_vector_product;
  constexpr int64_t kGatherMax = 1024;
  alignas(64) double b_stack[kGatherMax];
  std::vector<double> b_heap;
  const double* b_ptr = b;
  if (trans_b && ldb != 1) {
    double* dst = b_stack;
    if (k > kGatherMax) {
      b_heap.resize(static_cast<size_t>(k));
      dst = b_heap.data();
    }
    for (int64_t j = 0; j < k; ++j) dst[j] = b[j * ldb];
    b_ptr = dst;
  }
  const Index mi = static_cast<Index>(m);
  const Index ki = static_cast<Index>(k);
  const Index ldai = static_cast<Index>(lda);
  const_blas_data_mapper<double, Index, ColMajor> rhs(b_ptr, 1);
  if (!trans_a) {
    const_blas_data_mapper<double, Index, ColMajor> lhs(a, ldai);
    general_matrix_vector_product<
        Index, double, const_blas_data_mapper<double, Index, ColMajor>,
        ColMajor, false, double,
        const_blas_data_mapper<double, Index, ColMajor>, false, 0>::run(mi, ki,
                                                                        lhs,
                                                                        rhs,
                                                                        out, 1,
                                                                        alpha);
  } else {
    const_blas_data_mapper<double, Index, RowMajor> lhs(a, ldai);
    general_matrix_vector_product<
        Index, double, const_blas_data_mapper<double, Index, RowMajor>,
        RowMajor, false, double,
        const_blas_data_mapper<double, Index, ColMajor>, false, 0>::run(mi, ki,
                                                                        lhs,
                                                                        rhs,
                                                                        out, 1,
                                                                        alpha);
  }
}

void scale_out(double* out, int64_t mn, double beta) {
  if (beta == 0.0)
    std::fill_n(out, mn, 0.0);
  else if (beta != 1.0)
    for (int64_t i = 0; i < mn; ++i) out[i] *= beta;
}

#ifdef STANLI_SMALL_DGEMM_JIT
namespace mj = veclift;
using SmallTileFn = void (*)(int64_t k, const double* a, int64_t lda_b,
                             const double* b, int64_t bk_b, int64_t bn_b,
                             double* c, int64_t ldc_b, const double* ab);
// Unpacked NN/NT micro-kernel for (nv * lanes) x nc tiles (0 spills on
// x64-avx2 and a64-neon). bk_b/bn_b select NN (8, ldb*8) vs NT (ldb*8, 8);
// b0 never reads C so NaN outputs cannot leak when beta == 0.
bool build_nn_tile(const mj::Target& t, int nv, int nc, bool b0, mj::Code& c) {
  const int w = t.f64_lanes(), tot = nv * nc;
  const mj::Sig sig{mj::Type::Void, std::vector<mj::Type>(9, mj::Type::I64),
                    0b101001010};
  mj::Function fn;
  mj::Builder b(fn, w, sig);
  const mj::MemTag ta{1, true, false}, tb{2, true, false}, tc{3, false, false},
      tab{4, true, true};
  // Use unfused mul+add to match -ffp-contract=off reference rounding.
  auto efma = [&](mj::Value a, mj::Value x, mj::Value acc) {
    return b.add(b.mul(a, x), acc);
  };
  mj::Value k = b.arg(0), A = b.arg(1), lda = b.arg(2), B = b.arg(3);
  mj::Value bk = b.arg(4), bn = b.arg(5), C = b.arg(6), ldc = b.arg(7);
  mj::Value end_a = b.add(A, b.mul(k, lda)), z = b.splat(b.cf64(0.0));
  std::vector<mj::Type> pt(2 + tot, mj::Type::F64V), et(tot, mj::Type::F64V);
  pt[0] = pt[1] = mj::Type::I64;
  std::vector<mj::Value> init(2 + tot, z), nxt(2 + tot), acc(tot);
  init[0] = A;
  init[1] = B;
  mj::Block h = b.block(pt), ex = b.block(et);
  b.br(h, init);
  b.set_block(h);
  mj::Value ap = b.param(h, 0), bp = b.param(h, 1), av[2];
  for (int r = 0; r < nv; ++r)
    av[r] = b.load(mj::Type::F64V, ap, r * w * 8, ta);
  for (int i = 0; i < tot; ++i) acc[i] = b.param(h, 2 + i);
  for (int j = 0; j < nc; ++j, bp = b.add(bp, bn)) {
    mj::Value bv = b.splat(b.load(mj::Type::F64, bp, 0, tb));
    for (int r = 0; r < nv; ++r)
      acc[j * nv + r] = efma(av[r], bv, acc[j * nv + r]);
  }
  mj::Value apn = b.add(ap, lda);
  nxt[0] = apn;
  nxt[1] = b.add(b.param(h, 1), bk);
  std::copy(acc.begin(), acc.end(), nxt.begin() + 2);
  b.br_cond(b.cmp(mj::Cond::Ne, apn, end_a), h, nxt, ex, acc);
  b.set_block(ex);
  mj::Value al = b.splat(b.load(mj::Type::F64, b.arg(8), 0, tab));
  mj::Value bt = b0 ? z : b.splat(b.load(mj::Type::F64, b.arg(8), 8, tab));
  for (int j = 0; j < nc; ++j, C = b.add(C, ldc))
    for (int r = 0; r < nv; ++r) {
      const int32_t d = r * w * 8;
      mj::Value a = b.param(ex, j * nv + r);
      mj::Value res =
          b0 ? b.mul(al, a)
             : efma(al, a, b.mul(bt, b.load(mj::Type::F64V, C, d, tc)));
      b.store(res, C, d, tc);
    }
  b.ret();
  std::string err;
  if (!mj::verify(fn, &err)) return false;
  mj::optimize(fn);
  return mj::compile(fn, t, c, &err);
}
struct SmallGemmKernels {
  mj::OwnedExecSlab slab;
  int lanes = 0;
  SmallTileFn nn[2][3][2] = {};  // [nv-1][nc in {4,2,1}][beta_gen]
};
bool small_dgemm_jit(double* out, int64_t m, int64_t n, int64_t k,
                     const double* a, int64_t lda, bool ta, const double* b,
                     int64_t ldb, bool tb, double alpha, double beta) noexcept {
  if (!jit_blas::active()) return false;
  static mj::OnceCache<SmallGemmKernels> cache;
  const SmallGemmKernels* mk =
      cache.get_or_init([](uint64_t, SmallGemmKernels& out_mk) -> bool {
        try {
          const mj::Target t = mj::Target::host();
          if (t.f64_lanes() < 4 || !t.has_fma || !mj::host_can_run(t) ||
              !mj::install_supported())
            return false;
          mj::Code codes[12];
          std::string err;
          for (int i = 0; i < 12; ++i)
            if (!build_nn_tile(t, 1 + i / 6, 4 >> ((i / 2) % 3), (i % 2) == 0,
                               codes[i]))
              return false;
          if (!out_mk.slab.install(codes, 12, &err)) return false;
          out_mk.lanes = t.f64_lanes();
          for (int i = 0; i < 12; ++i)
            out_mk.nn[i / 6][(i / 2) % 3][i % 2] =
                out_mk.slab.entry_as<SmallTileFn>(i);
          return true;
        } catch (...) {
          return false;
        }
      });
  if (!mk) return false;
  alignas(64) double a_t[24 * 24];
  if (ta) {
    for (int64_t i = 0; i < m; ++i) {
      const double* src = a + i * lda;
      for (int64_t p = 0; p < k; ++p) a_t[i + p * m] = src[p];
    }
    a = a_t;
    lda = m;
  }
  const int g = (beta == 0.0) ? 0 : 1, w = mk->lanes;
  const double ab[2] = {alpha, beta};
  const int64_t lda_b = lda * 8, ldc_b = m * 8;
  const int64_t bk_b = tb ? ldb * 8 : 8, bn_b = tb ? 8 : ldb * 8;
  const int64_t i_lim = m & ~(int64_t{w} - 1), i2 = m & ~(int64_t{2 * w} - 1);
  for (int64_t j = 0, ni = 0; ni < 3; ++ni)
    for (const int nc = 4 >> ni; j + nc <= n; j += nc) {
      const double* bp = b + (tb ? j : j * ldb);
      double* cp = out + j * m;
      for (int64_t i = 0; i < i2; i += 2 * w)
        mk->nn[1][ni][g](k, a + i, lda_b, bp, bk_b, bn_b, cp + i, ldc_b, ab);
      for (int64_t i = i2; i < i_lim; i += w)
        mk->nn[0][ni][g](k, a + i, lda_b, bp, bk_b, bn_b, cp + i, ldc_b, ab);
    }
  for (int64_t jj = 0; i_lim < m && jj < n; ++jj) {
    const double* bp = b + jj * (tb ? 1 : ldb);
    const int64_t sb = tb ? ldb : 1;
    for (int64_t i = i_lim; i < m; ++i) {
      double s = 0.0;
      for (int64_t p = 0; p < k; ++p) s += a[i + p * lda] * bp[p * sb];
      double& d = out[i + jj * m];
      d = (g == 0) ? (alpha * s) : (alpha * s + beta * d);
    }
  }
  return true;
}
#endif

}  // namespace

void eigen_dgemm_into(double* out, int64_t m, int64_t n, int64_t k,
                      const double* a, int64_t lda, bool trans_a,
                      const double* b, int64_t ldb, bool trans_b, double alpha,
                      double beta) {
  if (m <= 0 || n <= 0) return;
  const int64_t mn = m * n;
  if (k <= 0 || alpha == 0.0) {
    scale_out(out, mn, beta);
    return;
  }
  if (m >= 8 && n >= 4 && k >= 4) {
    const int64_t a_span = (trans_a ? m - 1 : k - 1) * lda + (trans_a ? k : m);
    const int64_t b_span = (trans_b ? k - 1 : n - 1) * ldb + (trans_b ? n : k);
    if (!dense_blas::buffers_overlap(out, mn, a, a_span) &&
        !dense_blas::buffers_overlap(out, mn, b, b_span)) {
      if (dense_blas::use_gemm(m, n, k) &&
          dense_blas::gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb,
                           beta, out, m))
        return;
#ifdef STANLI_SMALL_DGEMM_JIT
      if (m <= 24 && n <= 24 && k <= 24 &&
          small_dgemm_jit(out, m, n, k, a, lda, trans_a, b, ldb, trans_b, alpha,
                          beta))
        return;
#endif
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
      if (m >= 16 && n >= 8 && k >= 8 && m * n * k >= 2048 &&
          avx2::available()) {
        avx2::dgemm_into(out, m, n, k, a, lda, trans_a, b, ldb, trans_b, alpha,
                         beta);
        return;
      }
#endif
    }
  }
  scale_out(out, mn, beta);
  using Eigen::Index;
  if (m == 1 && n == 1) {
    const Index sa = static_cast<Index>(trans_a ? 1 : lda);
    const Index sb = static_cast<Index>(trans_b ? ldb : 1);
    Eigen::Map<const Eigen::VectorXd, 0, Eigen::InnerStride<Eigen::Dynamic>> av(
        a, static_cast<Index>(k), Eigen::InnerStride<Eigen::Dynamic>(sa));
    Eigen::Map<const Eigen::VectorXd, 0, Eigen::InnerStride<Eigen::Dynamic>> bv(
        b, static_cast<Index>(k), Eigen::InnerStride<Eigen::Dynamic>(sb));
    out[0] += alpha * av.dot(bv);
    return;
  }
  if (n == 1) {
    eigen_dgemv_into(out, m, k, a, lda, trans_a, b, ldb, trans_b, alpha);
    return;
  }
  if (m == 1) {
    eigen_dgemv_into(out, n, k, b, ldb, !trans_b, a, lda, !trans_a, alpha);
    return;
  }
  auto dispatch = [&](Eigen::internal::level3_blocking<double, double>& blk) {
    auto run = [&](auto ta, auto tb) {
      Eigen::internal::general_matrix_matrix_product<
          Index, double, decltype(ta)::value, false, double,
          decltype(tb)::value, false, Eigen::ColMajor,
          1>::run(static_cast<Index>(m), static_cast<Index>(n),
                  static_cast<Index>(k), a, static_cast<Index>(lda), b,
                  static_cast<Index>(ldb), out, 1, static_cast<Index>(m), alpha,
                  blk, nullptr);
    };
    if (!trans_a && !trans_b) {
      run(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    } else if (!trans_a && trans_b) {
      run(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    } else if (trans_a && !trans_b) {
      run(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
    } else {
      run(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    }
  };
  constexpr int64_t kStackMax = 1024;
  if (k <= kStackMax / m && n <= kStackMax / k) {
    alignas(64) double a_buf[kStackMax];
    alignas(64) double b_buf[kStackMax];
    StackGemmBlocking blocking(a_buf, b_buf, static_cast<Index>(m),
                               static_cast<Index>(n), static_cast<Index>(k));
    dispatch(blocking);
    return;
  }
  Eigen::internal::gemm_blocking_space<Eigen::ColMajor, double, double,
                                       Eigen::Dynamic, Eigen::Dynamic,
                                       Eigen::Dynamic, 1, false>
      blocking(static_cast<Index>(m), static_cast<Index>(n),
               static_cast<Index>(k), 1, false);
  blocking.allocateAll();
  dispatch(blocking);
}

}  // namespace stanli
