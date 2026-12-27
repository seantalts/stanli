// The one instantiation of the Eigen kernels that
// runtime/include/stanli/eigen_instances.hpp declares `extern template` in
// the other sources.
#define STANLI_EIGEN_INSTANCES_DEFINE
#include <stanli/eigen_instances.hpp>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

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

}  // namespace

void eigen_dgemm_into(double* out, int64_t m, int64_t n, int64_t k,
                      const double* a, int64_t lda, bool trans_a,
                      const double* b, int64_t ldb, bool trans_b, double alpha,
                      double beta) {
  if (m <= 0 || n <= 0) return;
  const int64_t mn = m * n;
  if (beta == 0.0) {
    std::fill_n(out, mn, 0.0);
  } else if (beta != 1.0) {
    for (int64_t i = 0; i < mn; ++i) out[i] *= beta;
  }
  if (k <= 0 || alpha == 0.0) return;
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
