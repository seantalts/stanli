// Eigen's dense double kernels, compiled once for the whole runtime.
//
// Solves, triangular products, matrix products and LU factorizations on
// double matrices instantiate the same few Eigen kernels in most of the
// runtime's sources, and each instantiation costs compile time (the blocked
// kernels under them, gebp_kernel and the packing routines, are large).
// Eigen keeps these kernels out of line (most are EIGEN_DONT_INLINE) so that
// a library can instantiate them once. A source that includes this header
// before it uses them declares them `extern template`, and
// runtime/kernels/eigen_instances.cpp instantiates them; the generated code
// is the same Eigen code, only compiled in one place. The SIMD-dependent
// kernels (gebp_kernel and the packing routines, whose template arguments
// depend on the target's packet size) are only reached from inside the
// kernels listed here, so they are instantiated only in that one source too,
// with whatever -m flags every source shares.
//
// The list holds the instantiations that the runtime's sources use. One that
// is missing costs nothing but compile time: the sources that use it
// instantiate it themselves, as before. The template arguments read as in
// Eigen's own declarations: the storage orders are ColMajor (0) or RowMajor
// (1); Side is OnTheLeft (1) or OnTheRight (2); Mode is Lower (1), Upper (2),
// UnitLower (5) or UnitUpper (6).
//
// General matrix-vector products (general_matrix_vector_product) are included
// for the five double storage/version combinations used across the runtime so
// GCC emits one shared out-of-line copy instead of duplicating ~110 KB across
// dozens of translation units, while run() stays visible in Eigen's header.
//
// Only GCC and Clang (including MinGW and Emscripten) use the declarations.
// Under MSVC, which treats explicit instantiation of inline members
// differently, every source keeps instantiating its own copies.
#ifndef STANLI_EIGEN_INSTANCES_HPP
#define STANLI_EIGEN_INSTANCES_HPP

#include <stan/math/prim/fun/Eigen.hpp>

#include <cstdint>

namespace stanli {

// Canonical column-major dense double GEMM:
//   out = beta * out + alpha * op(a) * op(b)
// where out is m x n (ldc = m), op(a) is m x k, and op(b) is k x n.
// Dispatches through the single general_matrix_matrix_product instantiation
// per (trans_a, trans_b) pair compiled in eigen_instances.cpp so callers
// do not duplicate generic_product_impl/dense_assignment_loop_impl for
// each Map/const/Transpose/UnaryOp expression type.
void eigen_dgemm_into(double* out, int64_t m, int64_t n, int64_t k,
                      const double* a, int64_t lda, bool trans_a,
                      const double* b, int64_t ldb, bool trans_b, double alpha,
                      double beta);

}  // namespace stanli

#if defined(__GNUC__) && !defined(_MSC_VER)

// X(...) is applied to each template-id, inside namespace Eigen::internal.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define STANLI_EIGEN_DOUBLE_INSTANCES(X)                                      \
  X(general_matrix_matrix_product<Index, double, 0, false, double, 0, false,  \
                                  0, 1>)                                      \
  X(general_matrix_matrix_product<Index, double, 0, false, double, 1, false,  \
                                  0, 1>)                                      \
  X(general_matrix_matrix_product<Index, double, 1, false, double, 0, false,  \
                                  0, 1>)                                      \
  X(general_matrix_matrix_product<Index, double, 1, false, double, 1, false,  \
                                  0, 1>)                                      \
  X(general_matrix_matrix_triangular_product<Index, double, 0, false, double, \
                                             1, false, 0, 1, 1, 0>)           \
  X(general_matrix_matrix_triangular_product<Index, double, 1, false, double, \
                                             0, false, 0, 1, 1, 0>)           \
  X(general_matrix_matrix_triangular_product<Index, double, 1, false, double, \
                                             0, false, 0, 1, 2, 0>)           \
  X(partial_lu_impl<double, 0, int, Dynamic>)                                 \
  X(partial_lu_impl<double, 1, int, Dynamic>)                                 \
  X(general_matrix_vector_product<                                            \
      Index, double, const_blas_data_mapper<double, Index, 0>, 0, false,      \
      double, const_blas_data_mapper<double, Index, 0>, false, 0>)            \
  X(general_matrix_vector_product<                                            \
      Index, double, const_blas_data_mapper<double, Index, 0>, 0, false,      \
      double, const_blas_data_mapper<double, Index, 1>, false, 0>)            \
  X(general_matrix_vector_product<                                            \
      Index, double, const_blas_data_mapper<double, Index, 0>, 0, false,      \
      double, const_blas_data_mapper<double, Index, 1>, false, 1>)            \
  X(general_matrix_vector_product<                                            \
      Index, double, const_blas_data_mapper<double, Index, 1>, 1, false,      \
      double, const_blas_data_mapper<double, Index, 0>, false, 0>)            \
  X(general_matrix_vector_product<                                            \
      Index, double, const_blas_data_mapper<double, Index, 1>, 1, false,      \
      double, const_blas_data_mapper<double, Index, 1>, false, 1>)            \
  X(product_triangular_matrix_matrix<double, Index, 1, false, 0, false, 0,    \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 1, false, 0, false, 1,    \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 1, false, 1, false, 0,    \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 1, true, 0, false, 0,     \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 1, true, 0, false, 1,     \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 1, true, 1, false, 0,     \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 2, false, 0, false, 0,    \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 2, false, 0, false, 1,    \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 2, true, 0, false, 0,     \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 2, true, 0, false, 1,     \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 2, true, 1, false, 0,     \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 5, true, 0, false, 0,     \
                                     false, 0, 1, 0>)                         \
  X(product_triangular_matrix_matrix<double, Index, 6, true, 1, false, 0,     \
                                     false, 0, 1, 0>)                         \
  X(triangular_matrix_vector_product<Index, 1, double, false, double, false,  \
                                     0, 0>)                                   \
  X(triangular_matrix_vector_product<Index, 2, double, false, double, false,  \
                                     0, 0>)                                   \
  X(triangular_matrix_vector_product<Index, 2, double, false, double, false,  \
                                     1, 0>)                                   \
  X(triangular_matrix_vector_product<Index, 6, double, false, double, false,  \
                                     1, 0>)                                   \
  X(triangular_solve_matrix<double, Index, 1, 1, false, 0, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 1, 1, false, 1, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 1, 2, false, 0, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 1, 2, false, 1, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 1, 5, false, 0, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 1, 5, false, 1, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 1, 6, false, 1, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 2, 1, false, 0, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 2, 1, false, 1, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 2, 2, false, 1, 0, 1>)             \
  X(triangular_solve_matrix<double, Index, 2, 5, false, 0, 0, 1>)             \
  X(triangular_solve_vector<double, double, Index, 1, 1, false, 0>)           \
  X(triangular_solve_vector<double, double, Index, 1, 2, false, 0>)           \
  X(triangular_solve_vector<double, double, Index, 1, 5, false, 0>)           \
  X(householder_qr_inplace_blocked<Matrix<double, Dynamic, Dynamic>,          \
                                   Matrix<double, Dynamic, 1>, double, true>)

#if EIGEN_VERSION_AT_LEAST(5, 0, 0)
#define STANLI_EIGEN_PARTIAL_PIV_LU(P)                         \
  P class PartialPivLU<Matrix<double, Dynamic, Dynamic>, int>; \
  P class PartialPivLU<Matrix<double, Dynamic, Dynamic, RowMajor>, int>;
#else
#define STANLI_EIGEN_PARTIAL_PIV_LU(P)                    \
  P class PartialPivLU<Matrix<double, Dynamic, Dynamic>>; \
  P class PartialPivLU<Matrix<double, Dynamic, Dynamic, RowMajor>>;
#endif

// The factorizations' out-of-line steps, applied to an explicit-instantiation
// prefix P (`template` or `extern template`), inside namespace Eigen: the
// partial-pivoting LU of a dense matrix and the Cholesky (LLT) and LDLT
// factorizations of its lower triangle.
#define STANLI_EIGEN_DOUBLE_FACTORIZATIONS(P)                                  \
  STANLI_EIGEN_PARTIAL_PIV_LU(P)                                               \
  P bool internal::ldlt_inplace<Lower>::unblocked<                             \
      Matrix<double, Dynamic, Dynamic>, Transpositions<Dynamic, Dynamic, int>, \
      Matrix<double, Dynamic, 1>>(Matrix<double, Dynamic, Dynamic>&,           \
                                  Transpositions<Dynamic, Dynamic, int>&,      \
                                  Matrix<double, Dynamic, 1>&,                 \
                                  internal::SignMatrix&);                      \
  P Index internal::llt_inplace<double, Lower>::blocked<                       \
      Matrix<double, Dynamic, Dynamic>>(Matrix<double, Dynamic, Dynamic>&);    \
  P Index internal::llt_inplace<double, Lower>::unblocked<                     \
      Matrix<double, Dynamic, Dynamic>>(Matrix<double, Dynamic, Dynamic>&);    \
  P Index internal::llt_inplace<double, Lower>::unblocked<                     \
      Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>>(       \
      Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>&);      \
  P void                                                                       \
  internal::evaluateProductBlockingSizesHeuristic<double, double, 1, Index>(   \
      Index&, Index&, Index&, Index);                                          \
  P void                                                                       \
  internal::evaluateProductBlockingSizesHeuristic<double, double, 4, Index>(   \
      Index&, Index&, Index&, Index);                                          \
  P void HouseholderSequence<Matrix<double, Dynamic, Dynamic>,                 \
                             Matrix<double, Dynamic, 1>, OnTheLeft>::          \
      evalTo<Matrix<double, Dynamic, Dynamic>, Matrix<double, Dynamic, 1>>(    \
          Matrix<double, Dynamic, Dynamic>&, Matrix<double, Dynamic, 1>&)      \
          const;                                                               \
  P void HouseholderSequence<                                                  \
      Matrix<double, Dynamic, Dynamic>, Matrix<double, Dynamic, 1>,            \
      OnTheLeft>::applyThisOnTheLeft<Matrix<double, Dynamic, Dynamic>,         \
                                     Matrix<double, 1, Dynamic, RowMajor>>(    \
      Matrix<double, Dynamic, Dynamic>&,                                       \
      Matrix<double, 1, Dynamic, RowMajor>&, bool) const;                      \
  P void internal::householder_qr_inplace_unblocked<                           \
      Matrix<double, Dynamic, Dynamic>, Matrix<double, Dynamic, 1>>(           \
      Matrix<double, Dynamic, Dynamic>&, Matrix<double, Dynamic, 1>&,          \
      double*);                                                                \
  P void internal::householder_qr_inplace_unblocked<                           \
      Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>,        \
      Block<Matrix<double, Dynamic, 1>, Dynamic, 1, false>>(                   \
      Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>&,       \
      Block<Matrix<double, Dynamic, 1>, Dynamic, 1, false>&, double*);         \
  P void internal::apply_block_householder_on_the_left<                        \
      Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>,        \
      Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>,        \
      Block<Matrix<double, Dynamic, 1>, Dynamic, 1, false>>(                   \
      Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>&,       \
      const Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>&, \
      const Block<Matrix<double, Dynamic, 1>, Dynamic, 1, false>&, bool);      \
  P void internal::make_block_householder_triangular_factor<                   \
      Matrix<double, Dynamic, Dynamic, RowMajor>,                              \
      Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>,        \
      Block<Matrix<double, Dynamic, 1>, Dynamic, 1, false>>(                   \
      Matrix<double, Dynamic, Dynamic, RowMajor>&,                             \
      const Block<Matrix<double, Dynamic, Dynamic>, Dynamic, Dynamic, false>&, \
      const Block<Matrix<double, Dynamic, 1>, Dynamic, 1, false>&);            \
  P void internal::apply_block_householder_on_the_left<                        \
      Block<Matrix<double, Dynamic, Dynamic, ColMajor, 8, 8>, Dynamic,         \
            Dynamic, false>,                                                   \
      Block<Matrix<double, Dynamic, Dynamic, ColMajor, 8, 8>, Dynamic,         \
            Dynamic, false>,                                                   \
      VectorBlock<const Matrix<double, Dynamic, 1, ColMajor, 8, 1>, Dynamic>>( \
      Block<Matrix<double, Dynamic, Dynamic, ColMajor, 8, 8>, Dynamic,         \
            Dynamic, false>&,                                                  \
      const Block<Matrix<double, Dynamic, Dynamic, ColMajor, 8, 8>, Dynamic,   \
                  Dynamic, false>&,                                            \
      const VectorBlock<const Matrix<double, Dynamic, 1, ColMajor, 8, 1>,      \
                        Dynamic>&,                                             \
      bool);                                                                   \
  P void internal::make_block_householder_triangular_factor<                   \
      Matrix<double, Dynamic, Dynamic, RowMajor>,                              \
      Block<Matrix<double, Dynamic, Dynamic, ColMajor, 8, 8>, Dynamic,         \
            Dynamic, false>,                                                   \
      VectorBlock<const Matrix<double, Dynamic, 1, ColMajor, 8, 1>, Dynamic>>( \
      Matrix<double, Dynamic, Dynamic, RowMajor>&,                             \
      const Block<Matrix<double, Dynamic, Dynamic, ColMajor, 8, 8>, Dynamic,   \
                  Dynamic, false>&,                                            \
      const VectorBlock<const Matrix<double, Dynamic, 1, ColMajor, 8, 1>,      \
                        Dynamic>&);                                            \
  P class ColPivHouseholderQR<Matrix<double, Dynamic, Dynamic>>;               \
  P SelfAdjointEigenSolver<Matrix<double, Dynamic, Dynamic>>::                 \
      SelfAdjointEigenSolver(                                                  \
          const EigenBase<Matrix<double, Dynamic, Dynamic>>&, int);            \
  P ComputationInfo internal::computeFromTridiagonal_impl<                     \
      Matrix<double, Dynamic, Dynamic>, Matrix<double, Dynamic, 1>,            \
      Matrix<double, Dynamic, 1>>(Matrix<double, Dynamic, 1>&,                 \
                                  Matrix<double, Dynamic, 1>&, Index, bool,    \
                                  Matrix<double, Dynamic, Dynamic>&);          \
  P void internal::tridiagonalization_inplace<                                 \
      Matrix<double, Dynamic, Dynamic>, Matrix<double, Dynamic, 1>>(           \
      Matrix<double, Dynamic, Dynamic>&, Matrix<double, Dynamic, 1>&);         \
  P LDLT<Matrix<double, Dynamic, Dynamic>, Lower>::LDLT(                       \
      const EigenBase<Matrix<double, Dynamic, Dynamic>>&);                     \
  P void                                                                       \
  LDLT<Matrix<double, Dynamic, Dynamic>,                                       \
       Lower>::_solve_impl_transposed<true, Matrix<double, Dynamic, Dynamic>,  \
                                      Matrix<double, Dynamic, Dynamic>>(       \
      const Matrix<double, Dynamic, Dynamic>&,                                 \
      Matrix<double, Dynamic, Dynamic>&) const;
// NOLINTEND(bugprone-macro-parentheses)

#ifndef STANLI_EIGEN_INSTANCES_DEFINE
namespace Eigen {
namespace internal {
#define STANLI_EIGEN_EXTERN(...) extern template struct __VA_ARGS__;
STANLI_EIGEN_DOUBLE_INSTANCES(STANLI_EIGEN_EXTERN)
#undef STANLI_EIGEN_EXTERN
}  // namespace internal
STANLI_EIGEN_DOUBLE_FACTORIZATIONS(extern template)
}  // namespace Eigen
#endif

#endif  // defined(__GNUC__) && !defined(_MSC_VER)

#endif  // STANLI_EIGEN_INSTANCES_HPP
