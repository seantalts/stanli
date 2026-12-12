// Opcode registry. Every op, native or legacy, presents the same interface.
#ifndef STANLI_OPTABLE_HPP
#define STANLI_OPTABLE_HPP

#include <stanli/row_kernel.hpp>
#include <stanli/kernel_types.hpp>

#include <cmath>
#include <limits>
#include <optional>
#include <string_view>

namespace stanli {

// The enum and the name table are generated from this list. The scalar
// binary ops also appear in the STANLI_SCALAR_BINARY*_LIST lists below, which
// give their evaluators.
#define STANLI_OPCODE_LIST(X)         \
  X(OP_ADD_N)                         \
  X(OP_MATVEC)                        \
  X(OP_POISSON_LOG_LPMF)              \
  X(OP_BERNOULLI_LOGIT_LPMF)          \
  X(OP_BERNOULLI_LPMF)                \
  X(OP_POISSON_LPMF)                  \
  X(OP_NEG_BINOMIAL_2_LPMF)           \
  X(OP_BINOMIAL_LPMF)                 \
  X(OP_BINOMIAL_LOGIT_LPMF)           \
  X(OP_BERNOULLI_LOGIT_GLM_LPMF)      \
  X(OP_POISSON_LOG_GLM_LPMF)          \
  X(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF)   \
  X(OP_BETA_BINOMIAL_LPMF)            \
  X(OP_LOGIT)                         \
  X(OP_MEAN)                          \
  X(OP_SD)                            \
  X(OP_VARIANCE)                      \
  X(OP_REP_VEC)                       \
  X(OP_INDEX)                         \
  X(OP_SET_INDEX)                     \
  X(OP_SET_INDEX_INPLACE)             \
  X(OP_SLICE)                         \
  X(OP_SET_SLICE)                     \
  X(OP_SET_SLICE_INPLACE)             \
  X(OP_SET_SLICE_STRIDED)             \
  X(OP_SET_SLICE_STRIDED_INPLACE)     \
  X(OP_SLICE_STRIDED)                 \
  X(OP_GATHER)                        \
  X(OP_CONCAT2)                       \
  X(OP_REP_MAT)                       \
  X(OP_GP_COV)                        \
  X(OP_DIAG_MATRIX)                   \
  X(OP_CHOLESKY)                      \
  X(OP_MULTI_NORMAL_CHOL_LPDF)        \
  X(OP_MULTI_NORMAL_LPDF)             \
  X(OP_MULTI_NORMAL_PREC_LPDF)        \
  X(OP_GEMM)                          \
  X(OP_MDIVIDE_LEFT)                  \
  X(OP_MDIVIDE_RIGHT)                 \
  X(OP_MDIVIDE_LEFT_SPD)              \
  X(OP_MDIVIDE_RIGHT_SPD)             \
  X(OP_MDIVIDE_LEFT_TRI_LOW)          \
  X(OP_MDIVIDE_RIGHT_TRI_LOW)         \
  X(OP_LOG_SOFTMAX)                   \
  X(OP_CONSTRAIN_CHOL_CORR)           \
  X(OP_LKJ_CORR_CHOL_LPDF)            \
  X(OP_LKJ_CORR_LPDF)                 \
  X(OP_WISHART_LPDF)                  \
  X(OP_INV_WISHART_LPDF)              \
  X(OP_WISHART_CHOL_LPDF)             \
  X(OP_INV_WISHART_CHOL_LPDF)         \
  X(OP_MULTI_GP_LPDF)                 \
  X(OP_MULTI_GP_CHOL_LPDF)            \
  X(OP_MULTI_STUDENT_T_LPDF)          \
  X(OP_MULTI_STUDENT_T_CHOL_LPDF)     \
  X(OP_MULTINOMIAL_LPMF)              \
  X(OP_MULTINOMIAL_LOGIT_LPMF)        \
  X(OP_DIRICHLET_MULTINOMIAL_LPMF)    \
  X(OP_ORDERED_PROBIT_LPMF)           \
  X(OP_ORDERED_LOGISTIC_LPMF)         \
  X(OP_WIENER_LPDF)                   \
  X(OP_WIENER_PACKED_LPDF)            \
  X(OP_LKJ_COV_LPDF)                  \
  X(OP_BINOMIAL_LOGIT_GLM_LPMF)       \
  X(OP_CATEGORICAL_LOGIT_GLM_LPMF)    \
  X(OP_ORDERED_LOGISTIC_GLM_LPMF)     \
  X(OP_NORMAL_ID_GLM_LPDF)            \
  X(OP_TRANSPOSE)                     \
  X(OP_ALGEBRA_SOLVER)                \
  X(OP_QUADRATURE)                    \
  X(OP_ODE)                           \
  X(OP_RNG)                           \
  X(OP_REDUCE_SUM)                    \
  X(OP_COMPARE)                       \
  X(OP_INT_ARITH)                     \
  X(OP_SELECT)                        \
  X(OP_REP_VEC_DYNAMIC)               \
  X(OP_INDEX_DYNAMIC)                 \
  X(OP_SET_INDEX_DYNAMIC)             \
  X(OP_MATRIX_EXP_DYNAMIC)            \
  X(OP_EIGENVALUES_SYM)               \
  X(OP_EIGENVECTORS_SYM)              \
  X(OP_LOG_SUM_EXP)                   \
  X(OP_LOG_SUM_EXP_ROWS)              \
  X(OP_SUM_ROWS)                      \
  X(OP_REDUCE_ROWS)                   \
  X(OP_LSE2)                          \
  X(OP_LOG_DIFF_EXP)                  \
  X(OP_LOG_MIX)                       \
  X(OP_SOFTMAX)                       \
  X(OP_SUM_VEC)                       \
  X(OP_ADD)                           \
  X(OP_SUB)                           \
  X(OP_MUL)                           \
  X(OP_DIV)                           \
  X(OP_POW)                           \
  X(OP_DOT)                           \
  X(OP_GROUP_DOT)                     \
  X(OP_NEG)                           \
  X(OP_EXPV)                          \
  X(OP_LOGV)                          \
  X(OP_INV_LOGIT)                     \
  X(OP_SQRT)                          \
  X(OP_SQUARE)                        \
  X(OP_LOG1M)                         \
  X(OP_TANHV)                         \
  X(OP_TRIGAMMA)                      \
  X(OP_CUMSUM)                        \
  X(OP_SORT_ASC)                      \
  X(OP_SORT_DESC)                     \
  X(OP_ORDERING)                      \
  X(OP_FMA)                           \
  X(OP_ATAN2)                         \
  X(OP_BETA_FN)                       \
  X(OP_FDIM)                          \
  X(OP_FMAX)                          \
  X(OP_FMIN)                          \
  X(OP_FMOD)                          \
  X(OP_GAMMA_P)                       \
  X(OP_GAMMA_Q)                       \
  X(OP_HYPOT)                         \
  X(OP_LBETA)                         \
  X(OP_LCHOOSE)                       \
  X(OP_LMULTIPLY)                     \
  X(OP_LOG_FALLING_FACTORIAL)         \
  X(OP_LOG_INV_LOGIT_DIFF)            \
  X(OP_LOG_MODIFIED_BESSEL_1)         \
  X(OP_LOG_RISING_FACTORIAL)          \
  X(OP_OWENS_T)                       \
  X(OP_CHOOSE)                        \
  X(OP_BESSEL_1)                      \
  X(OP_BESSEL_2)                      \
  X(OP_MODIFIED_BESSEL_1)             \
  X(OP_MODIFIED_BESSEL_2)             \
  X(OP_BINARY_LOG_LOSS)               \
  X(OP_LMGAMMA)                       \
  X(OP_FALLING_FACTORIAL)             \
  X(OP_RISING_FACTORIAL)              \
  X(OP_LDEXP)                         \
  X(OP_CONSTRAIN_LOWER)               \
  X(OP_CONSTRAIN_UPPER)               \
  X(OP_CONSTRAIN_LU)                  \
  X(OP_CONSTRAIN_SIMPLEX)             \
  X(OP_CONSTRAIN_ORDERED)             \
  X(OP_CONSTRAIN_POS_ORDERED)         \
  X(OP_CONSTRAIN_OFFSET_MULT)         \
  X(OP_CONSTRAIN_UNIT_VECTOR)         \
  X(OP_CONSTRAIN_SUM_TO_ZERO)         \
  X(OP_CONSTRAIN_SUM_TO_ZERO_MAT)     \
  X(OP_CONSTRAIN_CORR_MATRIX)         \
  X(OP_CONSTRAIN_COV_MATRIX)          \
  X(OP_CONSTRAIN_CHOL_COV)            \
  X(OP_CONSTRAIN_STOCHASTIC_COLUMN)   \
  X(OP_CONSTRAIN_STOCHASTIC_ROW)      \
  X(OP_CHECK_STRUCTURED)              \
  X(OP_CHECK_MATCHING_DIMS)           \
  X(OP_CHECK_LOWER)                   \
  X(OP_CHECK_UPPER)                   \
  X(OP_CATEGORICAL)                   \
  X(OP_ALL_INTEGER_DENSITY)           \
  X(OP_RUNTIME_INT_DENSITY)           \
  X(OP_REJECT)                        \
  X(OP_PRINT)                         \
  X(OP_DIRICHLET_LPDF)                \
  X(OP_PROD_VEC)                      \
  X(OP_EXTREMA_VEC)                   \
  X(OP_DYNAMIC_SLICE)                 \
  X(OP_MATRIX_EXP)                    \
  X(OP_QUAD_FORM_SYM)                 \
  X(OP_INVERSE)                       \
  X(OP_INVERSE_SPD)                   \
  X(OP_LOG_DETERMINANT)               \
  X(OP_QUAD_FORM)                     \
  X(OP_ADD_DIAG)                      \
  X(OP_CROSSPROD)                     \
  X(OP_MULT_LOWER_TRI_SELF_TRANSPOSE) \
  X(OP_DAE)                           \
  X(OP_ODE_ADJOINT)                   \
  X(OP_STUDENT_T_QF)                  \
  X(OP_POISSON_BINOMIAL)              \
  X(OP_HYPERGEOMETRIC_1F0)            \
  X(OP_RESERVED_0)                    \
  X(OP_RESERVED_1)                    \
  X(OP_RESERVED_2)                    \
  X(OP_SEGMENT_SUM)                   \
  X(OP_TO_INT)                        \
  X(OP_CHECK_OFFSET_MULTIPLIER)       \
  X(OP_DETERMINANT)                   \
  X(OP_LOG_DETERMINANT_SPD)           \
  X(OP_CHOL2INV)                      \
  X(OP_GENERALIZED_INVERSE)           \
  X(OP_QR_Q)                          \
  X(OP_QR_R)                          \
  X(OP_QR_THIN_Q)                     \
  X(OP_QR_THIN_R)                     \
  X(OP_MATRIX_POWER)                  \
  X(OP_TRACE_QUAD_FORM)               \
  X(OP_TRACE_GEN_QUAD_FORM)           \
  X(OP_MATRIX_EXP_MULTIPLY)           \
  X(OP_SCALE_MATRIX_EXP_MULTIPLY)     \
  X(OP_TRACE_DOT)                     \
  X(OP_TRACE)                         \
  X(OP_NORM1)                         \
  X(OP_NORM2)                         \
  X(OP_DISTANCE)                      \
  X(OP_INC_BETA)                      \
  X(OP_INV_INC_BETA)                  \
  X(OP_HYPERGEOMETRIC_2F1)            \
  X(OP_HYPERGEOMETRIC_3F2)            \
  X(OP_HYPERGEOMETRIC_PFQ)            \
  X(OP_LOG_MIX_VEC)                   \
  X(OP_HMM_MARGINAL)                  \
  X(OP_HMM_HIDDEN_STATE_PROB)         \
  X(OP_GAUSSIAN_DLM_OBS_LPDF)         \
  X(OP_QUANTILE)                      \
  X(OP_CSR_MATRIX_TIMES_VECTOR)       \
  X(OP_CSR_TO_DENSE_MATRIX)           \
  X(OP_CHECK_LUB_FREE)                \
  X(OP_QR)                            \
  X(OP_QR_THIN)                       \
  X(OP_EIGENDECOMPOSE_SYM)            \
  X(OP_SVD)                           \
  X(OP_MULTINOMIAL_SOFTMAX_LPMF)      \
  X(OP_LINSPACED_INT_DYNAMIC)         \
  X(OP_DIAG_MULTIPLY)                 \
  X(OP_FREE_STRUCTURED)

// Scalar densities, one line each: this list generates the opcode, the
// name, the kernel, its registration, and the lowering table entry
// (densities.cpp, lower.cpp). They are all the same shape --
// density_fwd_v<N> over stan-math's propto-true/false pair, with
// density_bwd<N> contracting the stashed partials -- so the only
// things that vary are the stan-math name and the argument count.
// Discrete densities are not here: an integer outcome needs idata
// plumbing that differs per distribution.
//
// The last field is the instantiation tier, two independent bits over
// what CmdStan gets for free by instantiating only the one combination
// your model uses. A density instantiates stan-math's template once per
// activity mask and per scalar-or-vector shape of its arguments, for propto
// and again for the full form, then once per mask for each of those in the
// elementwise form: about 2 * 4^N + 2 * 2^N copies for N arguments, and about
// 630 KB of object for a 3-argument density.
//
//   bit 1 (2): instantiate the propto family. Term-dropping is keyed on
//              the argument TYPES, so propto only means anything with the
//              per-mask dispatch; the two always come together. Without
//              this bit, `y ~ foo(...)` evaluates the full density: same
//              gradient, lp off by a constant.
//   bit 0 (1): instantiate the mask dispatch for the full form. Without
//              it one all-active binding covers every mask -- the value
//              does not depend on the mask with propto off -- but data
//              arguments bind as recorder scalars, so their partials are
//              computed and thrown away. On radon_pooled (a vectorized
//              normal over 919 data points) that cost 30-40%.
//
// So: 3 is the whole ladder, for the densities models lean on; 2 keeps
// exact propto lp and pays the collapse only on an explicit
// `target += foo_lpdf(...)`; 1 is fast but constant-shifted lp; 0 binds every
// argument as autodiff for the full form only, 2^N shapes plus one
// elementwise copy, and is how the long tail gets to exist at all.
#define STANLI_DENSITY_FULL_MASKS 1
#define STANLI_DENSITY_PROPTO 2
// The sub-lists are the shard boundaries. Each one is a translation unit
// (densities_*.cpp), because the instantiations are what make this
// expensive to compile: the tier-3 distributions below expand to about
// 2 * 4^N copies of a stan-math template each, and one file holding all of them
// peaked at 7.6 GB of compiler memory. Splitting is the only lever, since
// the instantiations themselves are the product.
//
// Balance them by COST, not by count. A tier-3 four-argument density is
// worth about eight tier-2 two-argument ones, which is why the lists differ
// in length.
#define STANLI_SCALAR_DENSITY_LIST_COMMON_A(X) \
  X(OP_NORMAL_LPDF, normal_lpdf, 3, 3)         \
  X(OP_CAUCHY_LPDF, cauchy_lpdf, 3, 3)         \
  X(OP_GAMMA_LPDF, gamma_lpdf, 3, 3)           \
  X(OP_BETA_LPDF, beta_lpdf, 3, 3)             \
  X(OP_LOGNORMAL_LPDF, lognormal_lpdf, 3, 3)   \
  X(OP_STD_NORMAL_LPDF, std_normal_lpdf, 1, 3)

#define STANLI_SCALAR_DENSITY_LIST_REST_B(X) \
  X(OP_STUDENT_T_LPDF, student_t_lpdf, 4, 3) \
  X(OP_VON_MISES_LPDF, von_mises_lpdf, 3, 2)

// The densities whose kernel comes from the Stan standard library
// (runtime/stdlib, kernels/stdlib_densities*.cpp) rather than from an
// instantiation of Stan Math. They keep every other property of the list.
// Split across two TUs (_A and _B) so Clang ASan/UBSan builds stay fast and
// within 16 GB CI runner memory.
#define STANLI_STDLIB_DENSITY_LIST_A(X)                                  \
  X(OP_WEIBULL_LPDF, weibull_lpdf, 3, 3)                                 \
  X(OP_INV_GAMMA_LPDF, inv_gamma_lpdf, 3, 3)                             \
  X(OP_SKEW_DOUBLE_EXPONENTIAL_LPDF, skew_double_exponential_lpdf, 4, 2) \
  X(OP_PARETO_TYPE_2_LPDF, pareto_type_2_lpdf, 4, 2)                     \
  X(OP_EXPONENTIAL_LPDF, exponential_lpdf, 2, 3)                         \
  X(OP_DOUBLE_EXP_LPDF, double_exponential_lpdf, 3, 3)                   \
  X(OP_LOGISTIC_LPDF, logistic_lpdf, 3, 3)                               \
  X(OP_UNIFORM_LPDF, uniform_lpdf, 3, 3)                                 \
  X(OP_CHI_SQUARE_LPDF, chi_square_lpdf, 2, 2)                           \
  X(OP_INV_CHI_SQUARE_LPDF, inv_chi_square_lpdf, 2, 2)                   \
  X(OP_SCALED_INV_CHI_SQUARE_LPDF, scaled_inv_chi_square_lpdf, 3, 2)     \
  X(OP_FRECHET_LPDF, frechet_lpdf, 3, 2)

#define STANLI_STDLIB_DENSITY_LIST_B(X)                  \
  X(OP_GUMBEL_LPDF, gumbel_lpdf, 3, 2)                   \
  X(OP_LOGLOGISTIC_LPDF, loglogistic_lpdf, 3, 2)         \
  X(OP_PARETO_LPDF, pareto_lpdf, 3, 2)                   \
  X(OP_RAYLEIGH_LPDF, rayleigh_lpdf, 2, 2)               \
  X(OP_BETA_PROPORTION_LPDF, beta_proportion_lpdf, 3, 2) \
  X(OP_EXP_MOD_NORMAL_LPDF, exp_mod_normal_lpdf, 4, 2)   \
  X(OP_SKEW_NORMAL_LPDF, skew_normal_lpdf, 4, 2)

#define STANLI_STDLIB_DENSITY_LIST(X) \
  STANLI_STDLIB_DENSITY_LIST_A(X)     \
  STANLI_STDLIB_DENSITY_LIST_B(X)

// Densities whose scalar (N == 1) calls inline into High-stage StanLIR from
// runtime/stdlib/<base>.stan while N > 1 calls keep their existing kernels
// (e.g. hand-fused SIMD kernels).
#define STANLI_STDLIB_INLINE_ONLY_LIST(X)   \
  X(OP_NORMAL_LPDF, normal_lpdf, 3)         \
  X(OP_STD_NORMAL_LPDF, std_normal_lpdf, 1) \
  X(OP_STUDENT_T_LPDF, student_t_lpdf, 4)   \
  X(OP_GAMMA_LPDF, gamma_lpdf, 3)           \
  X(OP_BETA_LPDF, beta_lpdf, 3)             \
  X(OP_LOGNORMAL_LPDF, lognormal_lpdf, 3)   \
  X(OP_CAUCHY_LPDF, cauchy_lpdf, 3)

// Discrete densities (LPMFs) whose kernel comes from the Stan standard library
// (runtime/stdlib, kernels/stdlib_densities.cpp). Each entry carries
// (opcode, fn, n_int, n_real, tier): n_int leading integer arguments ride in
// idata (flat for 1-int, IntGroups for 2-int) and n_real real arguments ride
// in ctx.in[0..n_real-1].
#define STANLI_STDLIB_LPMF_LIST(X)                                \
  X(OP_BERNOULLI_LPMF, bernoulli_lpmf, 1, 1, 3)                   \
  X(OP_POISSON_LPMF, poisson_lpmf, 1, 1, 3)                       \
  X(OP_POISSON_LOG_LPMF, poisson_log_lpmf, 1, 1, 3)               \
  X(OP_NEG_BINOMIAL_2_LPMF, neg_binomial_2_lpmf, 1, 2, 3)         \
  X(OP_NEG_BINOMIAL_2_LOG_LPMF, neg_binomial_2_log_lpmf, 1, 2, 3) \
  X(OP_NEG_BINOMIAL_LPMF, neg_binomial_lpmf, 1, 2, 2)             \
  X(OP_BETA_NEG_BINOMIAL_LPMF, beta_neg_binomial_lpmf, 1, 3, 2)   \
  X(OP_YULE_SIMON_LPMF, yule_simon_lpmf, 1, 1, 2)                 \
  X(OP_BETA_BINOMIAL_LPMF, beta_binomial_lpmf, 2, 2, 2)

// Discrete densities (LPMFs) whose scalar (N == 1) calls inline into
// High-stage StanLIR from runtime/stdlib/<base>.stan while fallback calls keep
// their native C++ kernels in densities_lpmf.cpp.
#define STANLI_STDLIB_LPMF_INLINE_ONLY_LIST(X)           \
  X(OP_BERNOULLI_LOGIT_LPMF, bernoulli_logit_lpmf, 1, 1) \
  X(OP_BINOMIAL_LPMF, binomial_lpmf, 2, 1)               \
  X(OP_BINOMIAL_LOGIT_LPMF, binomial_logit_lpmf, 2, 1)

// For each standard-library density: where Stan Math runs its argument
// checks relative to its early returns of 0, for an empty argument and for
// a propto call with no autodiff argument (StdlibChecks), and the arguments
// by the names that its runtime/stdlib source gives them, in Stan's order.
// tools/stdlib_emit/gen_stdlib.py reads this table (execution_manifest
// --stdlib-table) and fails on any mismatch with the functions in the
// source.
#define STANLI_STDLIB_DENSITY_ARGS(X)                           \
  X(weibull_lpdf, First, y, alpha, sigma)                       \
  X(inv_gamma_lpdf, First, y, alpha, beta)                      \
  X(skew_double_exponential_lpdf, AfterBoth, y, mu, sigma, tau) \
  X(pareto_type_2_lpdf, AfterEmpty, y, mu, lambda, alpha)       \
  X(exponential_lpdf, First, y, beta)                           \
  X(double_exponential_lpdf, AfterBoth, y, mu, sigma)           \
  X(logistic_lpdf, First, y, mu, sigma)                         \
  X(uniform_lpdf, First, y, alpha, beta)                        \
  X(exp_mod_normal_lpdf, First, y, mu, sigma, lambda)           \
  X(skew_normal_lpdf, First, y, mu, sigma, alpha)               \
  X(normal_lpdf, First, y, mu, sigma)                           \
  X(std_normal_lpdf, First, y)                                  \
  X(student_t_lpdf, First, y, nu, mu, sigma)                    \
  X(gamma_lpdf, First, y, alpha, beta)                          \
  X(beta_lpdf, AfterEmpty, y, alpha, beta)                      \
  X(lognormal_lpdf, First, y, mu, sigma)                        \
  X(cauchy_lpdf, AfterBoth, y, mu, sigma)                       \
  X(chi_square_lpdf, First, y, nu)                              \
  X(inv_chi_square_lpdf, First, y, nu)                          \
  X(scaled_inv_chi_square_lpdf, First, y, nu, s)                \
  X(frechet_lpdf, First, y, alpha, sigma)                       \
  X(gumbel_lpdf, First, y, mu, beta)                            \
  X(loglogistic_lpdf, First, y, alpha, beta)                    \
  X(pareto_lpdf, AfterEmpty, y, y_min, alpha)                   \
  X(rayleigh_lpdf, First, y, sigma)                             \
  X(beta_proportion_lpdf, AfterEmpty, y, mu, kappa)             \
  X(bernoulli_lpmf, First, y, theta)                            \
  X(bernoulli_logit_lpmf, AfterEmpty, y, alpha)                 \
  X(poisson_lpmf, First, y, lambda)                             \
  X(poisson_log_lpmf, First, y, alpha)                          \
  X(neg_binomial_2_lpmf, First, y, mu, phi)                     \
  X(neg_binomial_2_log_lpmf, First, y, eta, phi)                \
  X(neg_binomial_lpmf, First, y, alpha, beta)                   \
  X(beta_neg_binomial_lpmf, AfterEmpty, y, r, alpha, beta)      \
  X(yule_simon_lpmf, AfterEmpty, y, alpha)                      \
  X(binomial_lpmf, First, n, N, theta)                          \
  X(binomial_logit_lpmf, First, n, N, alpha)                    \
  X(beta_binomial_lpmf, AfterEmpty, n, N, alpha, beta)          \
  X(std_normal_cdf, First, y)                                   \
  X(normal_cdf, First, y, mu, sigma)                            \
  X(exponential_cdf, First, y, beta)                            \
  X(exponential_lcdf, First, y, beta)                           \
  X(exponential_lccdf, First, y, beta)                          \
  X(weibull_cdf, First, y, alpha, sigma)                        \
  X(weibull_lcdf, First, y, alpha, sigma)                       \
  X(weibull_lccdf, First, y, alpha, sigma)                      \
  X(logistic_cdf, First, y, mu, sigma)                          \
  X(logistic_lcdf, First, y, mu, sigma)                         \
  X(logistic_lccdf, First, y, mu, sigma)                        \
  X(lognormal_cdf, First, y, mu, sigma)                         \
  X(lognormal_lcdf, First, y, mu, sigma)                        \
  X(lognormal_lccdf, First, y, mu, sigma)                       \
  X(pareto_type_2_cdf, AfterEmpty, y, mu, lambda, alpha)        \
  X(pareto_type_2_lcdf, AfterEmpty, y, mu, lambda, alpha)       \
  X(pareto_type_2_lccdf, AfterEmpty, y, mu, lambda, alpha)      \
  X(skew_double_exponential_cdf, First, y, mu, sigma, tau)      \
  X(skew_double_exponential_lcdf, First, y, mu, sigma, tau)     \
  X(skew_double_exponential_lccdf, First, y, mu, sigma, tau)    \
  X(gumbel_cdf, First, y, mu, beta)                             \
  X(gumbel_lcdf, First, y, mu, beta)                            \
  X(gumbel_lccdf, First, y, mu, beta)                           \
  X(frechet_cdf, First, y, alpha, sigma)                        \
  X(frechet_lcdf, First, y, alpha, sigma)                       \
  X(frechet_lccdf, First, y, alpha, sigma)                      \
  X(cauchy_cdf, First, y, mu, sigma)                            \
  X(cauchy_lcdf, First, y, mu, sigma)                           \
  X(cauchy_lccdf, First, y, mu, sigma)                          \
  X(uniform_cdf, First, y, alpha, beta)                         \
  X(uniform_lcdf, First, y, alpha, beta)                        \
  X(uniform_lccdf, First, y, alpha, beta)                       \
  X(pareto_cdf, AfterEmpty, y, y_min, alpha)                    \
  X(pareto_lcdf, AfterEmpty, y, y_min, alpha)                   \
  X(pareto_lccdf, AfterEmpty, y, y_min, alpha)                  \
  X(rayleigh_cdf, First, y, sigma)                              \
  X(rayleigh_lcdf, First, y, sigma)                             \
  X(rayleigh_lccdf, First, y, sigma)                            \
  X(loglogistic_cdf, First, y, alpha, beta)                     \
  X(double_exponential_cdf, First, y, mu, sigma)                \
  X(double_exponential_lcdf, First, y, mu, sigma)               \
  X(double_exponential_lccdf, First, y, mu, sigma)

// First: before both returns. AfterEmpty: after the return for an empty
// argument, before the propto one. AfterBoth: after both.
enum class StdlibChecks : uint8_t { First, AfterEmpty, AfterBoth };
struct StdlibDensityArgs {
  const char* fn;
  StdlibChecks checks;
  const char* names;  // "y, alpha, sigma"
  constexpr int count() const {
    int n = 1;
    for (const char* c = names; *c; ++c) n += *c == ',';
    return n;
  }
};
#define STANLI_STDLIB_ARGS_ROW(fn, checks, ...) \
  StdlibDensityArgs{#fn, StdlibChecks::checks, #__VA_ARGS__},
inline constexpr StdlibDensityArgs kStdlibDensityArgs[] = {
    STANLI_STDLIB_DENSITY_ARGS(STANLI_STDLIB_ARGS_ROW)};
#undef STANLI_STDLIB_ARGS_ROW
// How a standard-library check's reject formats its last operand, the bound
// it compares against, where Stan Math's message does not print it as a
// Stan reject prints a real: check_greater_or_equal and its kin format the
// bound with std::to_string ("0.750000"). One row per such check of a
// family, by the check's number k (<family>_check<k> in its source).
enum class StdlibBoundFormat : uint8_t { ToString };
// A row may name a family whose source waits in runtime/stdlib/pending.
#define STANLI_STDLIB_CHECK_BOUND_FORMATS(X) \
  X(pareto_type_2_lpdf, 1, ToString)         \
  X(uniform_lpdf, 4, ToString)               \
  X(pareto_type_2_cdf, 4, ToString)          \
  X(pareto_type_2_lcdf, 4, ToString)         \
  X(pareto_type_2_lccdf, 4, ToString)        \
  X(uniform_cdf, 4, ToString)                \
  X(uniform_lcdf, 4, ToString)               \
  X(uniform_lccdf, 4, ToString)
struct StdlibCheckBoundFormat {
  const char* fn;
  int check;
  StdlibBoundFormat format;
};
#define STANLI_STDLIB_BOUND_ROW(fn, check, format) \
  StdlibCheckBoundFormat{#fn, check, StdlibBoundFormat::format},
inline constexpr StdlibCheckBoundFormat kStdlibCheckBoundFormats[] = {
    STANLI_STDLIB_CHECK_BOUND_FORMATS(STANLI_STDLIB_BOUND_ROW)};
#undef STANLI_STDLIB_BOUND_ROW

constexpr const StdlibDensityArgs* stdlib_args(std::string_view fn) {
  for (const StdlibDensityArgs& r : kStdlibDensityArgs)
    if (fn == r.fn) return &r;
  return nullptr;
}

// The densities whose kernel instantiates Stan Math (densities_*.cpp).
#define STANLI_GRID_DENSITY_LIST(X)      \
  STANLI_SCALAR_DENSITY_LIST_COMMON_A(X) \
  STANLI_SCALAR_DENSITY_LIST_REST_B(X)

#define STANLI_SCALAR_DENSITY_LIST(X) \
  STANLI_GRID_DENSITY_LIST(X)         \
  STANLI_STDLIB_DENSITY_LIST(X)

// Discrete densities: an integer outcome that rides in idata instead of
// on a propagator edge, plus NReal real arguments that behave exactly like
// an lpdf's. The outcome is argument 0 in every Stan signature, so the
// lowering entry is NReal + 1 arguments with one int group, and the same
// tier field applies -- see the note above.
//
// The older lpmfs (poisson, bernoulli, binomial, the GLM) predate this
// list and stay hand-written: binomial carries two int groups and the GLM
// carries a data matrix, so they are not the same shape. What is here is
// everything whose outcome is a single int per lane.
#define STANLI_INT_DENSITY_LIST(X)                             \
  X(OP_NEG_BINOMIAL_2_LOG_LPMF, neg_binomial_2_log_lpmf, 2, 3) \
  X(OP_NEG_BINOMIAL_LPMF, neg_binomial_lpmf, 2, 2)             \
  X(OP_BETA_NEG_BINOMIAL_LPMF, beta_neg_binomial_lpmf, 3, 2)   \
  X(OP_YULE_SIMON_LPMF, yule_simon_lpmf, 1, 2)

// Distribution functions: cdf, lcdf, lccdf. Same shape as an lpdf --
// real arguments, partials through ops_partials -- with one difference:
// there is no propto form to instantiate, because a cumulative
// probability has no terms to drop. So these lists have no tier field:
// every entry gets the one all-active binding, as tier 0 does for a density.
//
// That is measured rather than assumed.
// These are not cheap functions the way an lpdf is: they pull in
// inc_beta, grad_reg_inc_gamma and friends, so an instantiation runs
// about 30 KB. Giving the thirteen common distributions the mask
// dispatch (2^N instantiations each) cost 4.8 MB of the library on its
// own -- more than the whole rest of this list. With one binding the 72
// functions together cost 2.2 MB. The price is that data arguments bind as
// recorder scalars and their partials are computed and dropped, which on
// a function called once per truncation bound is not where the time
// goes. If a profile ever says otherwise, give the cdf forward a mask
// dispatch for that function.
//
// This is what truncation runs on. `y ~ normal(mu, sigma) T[a, b]` is
// lowered by stanc3 into the density minus log_diff_exp of the two
// bounds' lcdfs, so a model with a T[] on it needs the lcdf and
// log_diff_exp and nothing else. Censoring uses the same pieces.
//
// The 27 discrete cdfs (poisson_lcdf and friends) are not here: their
// outcome is an int, which is the idata plumbing STANLI_INT_DENSITY_LIST
// handles, and no truncated discrete model has asked for them yet.
//
// von_mises is not here either, and for a reason worth keeping: its cdf
// does `res *= 0.0` on the scalar type at a degenerate endpoint. The
// recorder computes in doubles and carries no tape, so an assignment
// like that would change the value and leave the partials describing the
// old one. rvar has no arithmetic operators precisely so this fails to
// compile instead.
#define STANLI_SCALAR_CDF_LIST_A(X)                     \
  X(OP_BETA_CDF, beta_cdf, 3)                           \
  X(OP_BETA_LCCDF, beta_lccdf, 3)                       \
  X(OP_BETA_LCDF, beta_lcdf, 3)                         \
  X(OP_BETA_PROPORTION_LCCDF, beta_proportion_lccdf, 3) \
  X(OP_BETA_PROPORTION_LCDF, beta_proportion_lcdf, 3)   \
  X(OP_CHI_SQUARE_CDF, chi_square_cdf, 2)               \
  X(OP_CHI_SQUARE_LCCDF, chi_square_lccdf, 2)           \
  X(OP_CHI_SQUARE_LCDF, chi_square_lcdf, 2)             \
  X(OP_EXP_MOD_NORMAL_CDF, exp_mod_normal_cdf, 4)       \
  X(OP_EXP_MOD_NORMAL_LCCDF, exp_mod_normal_lccdf, 4)   \
  X(OP_EXP_MOD_NORMAL_LCDF, exp_mod_normal_lcdf, 4)     \
  X(OP_GAMMA_CDF, gamma_cdf, 3)                         \
  X(OP_GAMMA_LCCDF, gamma_lccdf, 3)                     \
  X(OP_GAMMA_LCDF, gamma_lcdf, 3)                       \
  X(OP_INV_CHI_SQUARE_CDF, inv_chi_square_cdf, 2)       \
  X(OP_INV_CHI_SQUARE_LCCDF, inv_chi_square_lccdf, 2)   \
  X(OP_INV_CHI_SQUARE_LCDF, inv_chi_square_lcdf, 2)     \
  X(OP_INV_GAMMA_CDF, inv_gamma_cdf, 3)                 \
  X(OP_INV_GAMMA_LCCDF, inv_gamma_lccdf, 3)             \
  X(OP_INV_GAMMA_LCDF, inv_gamma_lcdf, 3)

#define STANLI_SCALAR_CDF_LIST_B(X)                                 \
  X(OP_NORMAL_LCDF, normal_lcdf, 3)                                 \
  X(OP_SCALED_INV_CHI_SQUARE_CDF, scaled_inv_chi_square_cdf, 3)     \
  X(OP_SCALED_INV_CHI_SQUARE_LCCDF, scaled_inv_chi_square_lccdf, 3) \
  X(OP_SCALED_INV_CHI_SQUARE_LCDF, scaled_inv_chi_square_lcdf, 3)   \
  X(OP_SKEW_NORMAL_CDF, skew_normal_cdf, 4)                         \
  X(OP_SKEW_NORMAL_LCCDF, skew_normal_lccdf, 4)                     \
  X(OP_SKEW_NORMAL_LCDF, skew_normal_lcdf, 4)                       \
  X(OP_STD_NORMAL_LCDF, std_normal_lcdf, 1)                         \
  X(OP_STUDENT_T_CDF, student_t_cdf, 4)                             \
  X(OP_STUDENT_T_LCCDF, student_t_lccdf, 4)                         \
  X(OP_STUDENT_T_LCDF, student_t_lcdf, 4)

#define STANLI_REFLECTED_CDF_LIST(X)  \
  X(OP_NORMAL_LCCDF, normal_lccdf, 3) \
  X(OP_STD_NORMAL_LCCDF, std_normal_lccdf, 1)

// Elementary CDF/LCDF/LCCDFs whose kernel comes from the Stan standard library
// (runtime/stdlib/*_{cdf,lcdf,lccdf}.stan, kernels/stdlib_densities_cdf_*.cpp).
#define STANLI_STDLIB_CDF_LIST_A(X)               \
  X(OP_STD_NORMAL_CDF, std_normal_cdf, 1)         \
  X(OP_NORMAL_CDF, normal_cdf, 3)                 \
  X(OP_EXPONENTIAL_CDF, exponential_cdf, 2)       \
  X(OP_EXPONENTIAL_LCDF, exponential_lcdf, 2)     \
  X(OP_EXPONENTIAL_LCCDF, exponential_lccdf, 2)   \
  X(OP_WEIBULL_CDF, weibull_cdf, 3)               \
  X(OP_WEIBULL_LCDF, weibull_lcdf, 3)             \
  X(OP_WEIBULL_LCCDF, weibull_lccdf, 3)           \
  X(OP_LOGISTIC_CDF, logistic_cdf, 3)             \
  X(OP_LOGISTIC_LCDF, logistic_lcdf, 3)           \
  X(OP_LOGISTIC_LCCDF, logistic_lccdf, 3)         \
  X(OP_LOGNORMAL_CDF, lognormal_cdf, 3)           \
  X(OP_LOGNORMAL_LCDF, lognormal_lcdf, 3)         \
  X(OP_LOGNORMAL_LCCDF, lognormal_lccdf, 3)       \
  X(OP_PARETO_TYPE_2_CDF, pareto_type_2_cdf, 4)   \
  X(OP_PARETO_TYPE_2_LCDF, pareto_type_2_lcdf, 4) \
  X(OP_PARETO_TYPE_2_LCCDF, pareto_type_2_lccdf, 4)

#define STANLI_STDLIB_CDF_LIST_B(X)                                     \
  X(OP_SKEW_DOUBLE_EXPONENTIAL_CDF, skew_double_exponential_cdf, 4)     \
  X(OP_SKEW_DOUBLE_EXPONENTIAL_LCDF, skew_double_exponential_lcdf, 4)   \
  X(OP_SKEW_DOUBLE_EXPONENTIAL_LCCDF, skew_double_exponential_lccdf, 4) \
  X(OP_GUMBEL_CDF, gumbel_cdf, 3)                                       \
  X(OP_GUMBEL_LCDF, gumbel_lcdf, 3)                                     \
  X(OP_GUMBEL_LCCDF, gumbel_lccdf, 3)                                   \
  X(OP_FRECHET_CDF, frechet_cdf, 3)                                     \
  X(OP_FRECHET_LCDF, frechet_lcdf, 3)                                   \
  X(OP_FRECHET_LCCDF, frechet_lccdf, 3)                                 \
  X(OP_CAUCHY_CDF, cauchy_cdf, 3)                                       \
  X(OP_CAUCHY_LCDF, cauchy_lcdf, 3)                                     \
  X(OP_CAUCHY_LCCDF, cauchy_lccdf, 3)                                   \
  X(OP_UNIFORM_CDF, uniform_cdf, 3)                                     \
  X(OP_UNIFORM_LCDF, uniform_lcdf, 3)                                   \
  X(OP_UNIFORM_LCCDF, uniform_lccdf, 3)                                 \
  X(OP_PARETO_CDF, pareto_cdf, 3)                                       \
  X(OP_PARETO_LCDF, pareto_lcdf, 3)                                     \
  X(OP_PARETO_LCCDF, pareto_lccdf, 3)                                   \
  X(OP_RAYLEIGH_CDF, rayleigh_cdf, 2)                                   \
  X(OP_RAYLEIGH_LCDF, rayleigh_lcdf, 2)                                 \
  X(OP_RAYLEIGH_LCCDF, rayleigh_lccdf, 2)                               \
  X(OP_LOGLOGISTIC_CDF, loglogistic_cdf, 3)                             \
  X(OP_DOUBLE_EXPONENTIAL_CDF, double_exponential_cdf, 3)               \
  X(OP_DOUBLE_EXPONENTIAL_LCDF, double_exponential_lcdf, 3)             \
  X(OP_DOUBLE_EXPONENTIAL_LCCDF, double_exponential_lccdf, 3)

#define STANLI_STDLIB_CDF_LIST(X) \
  STANLI_STDLIB_CDF_LIST_A(X)     \
  STANLI_STDLIB_CDF_LIST_B(X)

#define STANLI_GRID_CDF_LIST(X) \
  STANLI_SCALAR_CDF_LIST_A(X)   \
  STANLI_SCALAR_CDF_LIST_B(X)   \
  STANLI_REFLECTED_CDF_LIST(X)

#define STANLI_SCALAR_CDF_LIST(X) \
  STANLI_GRID_CDF_LIST(X)         \
  STANLI_STDLIB_CDF_LIST(X)

// The same, for distributions whose outcome is an integer: the count
// rides in idata exactly as it does for the lpmfs, and the real
// arguments behave as above. Field 3 is the count of REAL arguments, so
// the lowering entry is one more than that with one int group.
//
// Not every discrete cdf fits: discrete_range is integers all the way
// down, so those three keep waiting for a layout rather than a list line.
// The binomials carry a second int group and have their own list below.
#define STANLI_INT_CDF_LIST(X)                              \
  X(OP_BERNOULLI_CDF, bernoulli_cdf, 1)                     \
  X(OP_BERNOULLI_LCCDF, bernoulli_lccdf, 1)                 \
  X(OP_BERNOULLI_LCDF, bernoulli_lcdf, 1)                   \
  X(OP_BETA_NEG_BINOMIAL_CDF, beta_neg_binomial_cdf, 3)     \
  X(OP_BETA_NEG_BINOMIAL_LCCDF, beta_neg_binomial_lccdf, 3) \
  X(OP_BETA_NEG_BINOMIAL_LCDF, beta_neg_binomial_lcdf, 3)   \
  X(OP_NEG_BINOMIAL_CDF, neg_binomial_cdf, 2)               \
  X(OP_NEG_BINOMIAL_LCCDF, neg_binomial_lccdf, 2)           \
  X(OP_NEG_BINOMIAL_LCDF, neg_binomial_lcdf, 2)             \
  X(OP_NEG_BINOMIAL_2_CDF, neg_binomial_2_cdf, 2)           \
  X(OP_POISSON_CDF, poisson_cdf, 1)                         \
  X(OP_POISSON_LCCDF, poisson_lccdf, 1)                     \
  X(OP_POISSON_LCDF, poisson_lcdf, 1)                       \
  X(OP_YULE_SIMON_CDF, yule_simon_cdf, 1)                   \
  X(OP_YULE_SIMON_LCCDF, yule_simon_lccdf, 1)               \
  X(OP_YULE_SIMON_LCDF, yule_simon_lcdf, 1)

// The binomials: an outcome group AND a trials group, so idata is the
// IntGroups (density_layout.hpp) their lpmfs already write rather than raw
// values. Field 3 is again the count of REAL arguments, so the lowering
// entry is two more than that with two int groups.
//
// Neither group is a lane broadcast the lowering can do on its own: a
// scalar group is flagged as one and stan-math broadcasts it, which is what
// keeps `binomial_lcdf(n | N, theta)` with a bare int `n` from arriving as
// a size-1 container.
#define STANLI_TWO_INT_CDF_LIST(X)                  \
  X(OP_BETA_BINOMIAL_CDF, beta_binomial_cdf, 2)     \
  X(OP_BETA_BINOMIAL_LCCDF, beta_binomial_lccdf, 2) \
  X(OP_BETA_BINOMIAL_LCDF, beta_binomial_lcdf, 2)   \
  X(OP_BINOMIAL_CDF, binomial_cdf, 1)               \
  X(OP_BINOMIAL_LCCDF, binomial_lccdf, 1)           \
  X(OP_BINOMIAL_LCDF, binomial_lcdf, 1)

// The distribution functions that cannot go through the recorder at all,
// whatever list they are put on. These build their result with arithmetic
// on the autodiff scalar rather than through stan-math's partials
// propagator -- von_mises_cdf writes `res *= 0.0` and compares
// `x_n == -pi`, neg_binomial_2_lcdf forms `phi_vec[i] / (phi_vec[i] +
// mu_vec[i])` -- and rvar deliberately has no operators (recorder.hpp),
// so listing them above produces a compile error rather than a wrong
// answer. The discriminator is mechanical: `grep -c
// operands_and_partials` on the prim header is 2 for everything on the
// lists above and 0 for these five.
//
// They get the nested var tape ordered_probit and wiener get, in
// matrix_fns.cpp, which has no restriction on what a density does with
// its scalar type and costs a tape per gradient call. Field 3 is the
// count of REAL arguments; the int list carries one integer group on top
// of that, exactly as STANLI_INT_CDF_LIST does.
#define STANLI_TAIL_CDF_LIST(X)             \
  X(OP_VON_MISES_CDF, von_mises_cdf, 3)     \
  X(OP_VON_MISES_LCCDF, von_mises_lccdf, 3) \
  X(OP_VON_MISES_LCDF, von_mises_lcdf, 3)

#define STANLI_TAIL_INT_CDF_LIST(X)                   \
  X(OP_NEG_BINOMIAL_2_LCCDF, neg_binomial_2_lccdf, 2) \
  X(OP_NEG_BINOMIAL_2_LCDF, neg_binomial_2_lcdf, 2)

// A unary may either always chain, chain only away from zero (abs), or be
// disconnected.  Disconnected is not the same as multiplying by a zero
// derivative: an infinite upstream adjoint must not turn 0 into NaN.
enum class UnaryTopology { Chained, Nonzero, Disconnected };

constexpr bool unary_has_pullback(UnaryTopology topology, double x) {
  switch (topology) {
    case UnaryTopology::Chained:
      return true;
    case UnaryTopology::Nonzero:
      return x != 0.0;
    case UnaryTopology::Disconnected:
      return false;
  }
  return false;
}

// Which of stan-math's pow overloads a call resolves to, decided from the
// static C++ types stanc3 emits and carried on the op.
enum PowZeroBaseLaw : uint8_t {
  kPowZeroBaseGuarded = 0,
  kPowZeroBaseScalar = 1,
  kPowZeroBaseMatrix = 2,
};

inline double pow_zero_base_partial(uint8_t law, double seed, double base,
                                    double exponent) {
  if (law == kPowZeroBaseGuarded) return 0.0;
  if (exponent == 1.0) return seed;
  if (exponent == -1.0) return -seed / (base * base);
  if (exponent == -2.0)
    return law == kPowZeroBaseMatrix ? std::numeric_limits<double>::quiet_NaN()
                                     : -2.0 * seed / (base * base * base);
  if (exponent == -0.5) return -0.5 * seed / (base * std::sqrt(base));
  return 0.0;
}

// A source matrix divided by a scalar uses Stan's reciprocal-multiply
// overload, even for a one-element matrix. Keep that static shape and the
// source scalar types through lowering; lengths alone cannot recover them.
enum DivVariant : uint8_t {
  kDivMatrixScalar = 1,
  kDivMatrixActive = 2,
  kDivScalarActive = 4,
  // Independent source scalar calls keep scalar arithmetic when vectorized.
  kDivScalarLanes = 8,
};

// ADD of one matrix and its transpose. The two views share scalar var
// nodes, so Stan's callback interleaves their updates coefficient by
// coefficient. idata[0] is the square matrix width.
enum AddVariant : uint8_t {
  kAddTransposeRight = 1,
  kAddTransposeLeft = 2,
};

// GROUP_DOT over contiguous groups (cell_stride 1), each summed the way
// OP_DOT sums one vector instead of strictly in order. Re-roll emits it
// for lanes that each ran OP_DOT, so every lane keeps its scalar value.
enum GroupDotVariant : uint8_t {
  kGroupDotAsDot = 1,
};

// Which DIV reverse-mode grouping a StanLIR Div carries in its law, as for
// PowZeroBaseLaw.
enum DivLaw : uint8_t {
  // -(u*a)/(b*b): stan-math's own var/var operator/, so a program that
  // runs this grouping stays bitwise identical to running it under
  // stan-math autodiff -- the contract a solver callback needs against
  // its var interpreter fallback.
  kDivReplayGrouping = 0,
  // da=u/b; db=-out*da: the graph elementwise division kernel's grouping,
  // so a DIV agrees with the graph kernel at magnitudes where squaring b
  // would overflow or underflow and the quotient itself would not.
  kDivSafeGrouping = 1,
};

inline void div_partials_replay(double u, double a, double b, double* da,
                                double* db) {
  *da = u / b;
  const double b2 = b * b;
  // Both forms, then a select (no branch, so that a loop of these
  // vectorizes); the same value as choosing first.
  const double squared = -(u * a) / b2;
  const double split = -(u / b) * (a / b);
  *db = (std::isfinite(b2) & (b2 != 0.0)) ? squared : split;
}

inline void div_partials(double u, double b, double out, double* da,
                         double* db) {
  const double ret = u / b;
  *da = ret;
  // With out = 0 (a = 0, or an underflow) the partial is 0 for a finite u,
  // even where u / b overflows (b subnormal) and -0 * inf would be NaN.
  *db = -out * (out == 0.0 ? u : ret);
}

// The derivative y * (1 - y) of the logistic function y = inv_logit(u), with
// y as the caller rounded it. Once y is near 1, 1 - y keeps none of y's
// digits (at u = 20 the slope is 2e-9 with an error of 1e-16), so from
// kLogisticSlopeFromTail on both factors come from q = t / (1 + t),
// t = exp(-u), the smaller of the two, as in the lower-upper bound transform
// (bound_transform.hpp). Measured against 80 digits, y * (1 - y) is within
// 2 ULP of the slope for u < 0.75 (2.5 ULP below 1), and the form from q
// within 3 ULP over |u| <= 750. For u < 0, y is the smaller factor itself.
// Only u >= 0.75 pays for the exp.
inline constexpr double kLogisticSlopeFromTail = 0.75;
// Variant bit of OP_INV_LOGIT and OP_LOGIT: every element takes the bits of
// the StanLIR Unary op, stan::math::inv_logit's value and logit's pullback
// seed / (x - x * x), so that a vector call can replace the Unary op.
inline constexpr uint8_t kUnaryScalarExact = 1;
inline double logistic_slope_from_tail(double u) {
  const double t = std::exp(-u);
  const double q = t / (1.0 + t);
  return q * (1.0 - q);
}
inline double logistic_slope(double u, double y) {
  return u < kLogisticSlopeFromTail ? y * (1.0 - y)
                                    : logistic_slope_from_tail(u);
}

// Derivative of erfc(x): -2/sqrt(pi) * exp(-x^2), given precomputed
// ex = exp(-x^2). For |x| > 2, puts back the rounding error of x^2 via
// Veltkamp-Dekker splitting (no libm fma call on baseline x86-64) so
// exp(-(x^2 + e)) stays within ~1 ULP for |x| <= 27.
inline constexpr double kTwoOverSqrtPi = 1.1283791670955125738961589031215452;

inline double erfc_slope_from_exp(double x, double ex) {
  if (ex == 0.0) return -0.0;
  if (std::fabs(x) <= 2.0) return -(kTwoOverSqrtPi * ex);
  const double x2 = x * x;
  const double c = 134217729.0 * x;
  const double xh = c - (c - x);
  const double xl = x - xh;
  const double e = ((xh * xh - x2) + 2.0 * xh * xl) + xl * xl;
  return -(kTwoOverSqrtPi * (ex * (1.0 - e)));
}

inline double erfc_slope(double x) {
  return erfc_slope_from_exp(x, std::exp(-(x * x)));
}

// Scalar unary math, one line each: opcode, kernel, registration, lowering
// entry and interpreter branch all come from here. `x` is the argument, `y`
// the already-computed output and `seed` the upstream adjoint. Keeping the
// ordered delta expression here matters: algebraically equal derivative-times-
// seed formulas can round differently. The final field owns topology.
//
// These are cheap in a way densities are not. A density instantiates
// stan-math's template once per activity mask and argument shape, for propto
// and for the full form, and again for the elementwise form: about
// 2 * 4^N + 2 * 2^N per distribution, about 630 KB of object each. An entry
// here costs about 5 KB, because the pullback delta is written out rather than
// obtained by instantiating an autodiff template. fn_sweep.py checks every one
// against CmdStan, which is what makes hand-written derivatives safe to write
// at this rate.
#define STANLI_SCALAR_UNARY_LIST(X)                                            \
  X(OP_LGAMMA, lgamma, stan::math::lgamma(x), seed* stan::math::digamma(x),    \
    UnaryTopology::Chained)                                                    \
  X(OP_DIGAMMA, digamma, stan::math::digamma(x),                               \
    seed* stan::math::trigamma(x), UnaryTopology::Chained)                     \
  X(OP_LOG1P, log1p, stan::math::log1p(x), seed / (1.0 + x),                   \
    UnaryTopology::Chained)                                                    \
  X(OP_EXPM1, expm1, stan::math::expm1(x),                                     \
    seed*(y > -0.5 ? y + 1.0 : std::exp(x)), UnaryTopology::Chained)           \
  X(OP_PHI, Phi, stan::math::Phi(x),                                           \
    (seed * stan::math::INV_SQRT_TWO_PI) * std::exp(-0.5 * x * x),             \
    UnaryTopology::Chained)                                                    \
  X(OP_INV_PHI, inv_Phi, stan::math::inv_Phi(x),                               \
    seed* std::exp(-stan::math::std_normal_lpdf(y)), UnaryTopology::Chained)   \
  X(OP_ERF, erf, std::erf(x),                                                  \
    seed*(stan::math::TWO_OVER_SQRT_PI * std::exp(-x * x)),                    \
    UnaryTopology::Chained)                                                    \
  X(OP_ERFC, erfc, std::erfc(x), seed* erfc_slope(x), UnaryTopology::Chained)  \
  X(OP_INV, inv, 1.0 / x,                                                      \
    -(std::isfinite(x * x) && x * x != 0.0 ? seed / (x * x) : (seed / x) / x), \
    UnaryTopology::Chained)                                                    \
  X(OP_INV_SQRT, inv_sqrt, stan::math::inv_sqrt(x),                            \
    -(std::isfinite(x * std::sqrt(x)) && x * std::sqrt(x) != 0.0               \
          ? (0.5 * seed) / (x * std::sqrt(x))                                  \
          : ((0.5 * seed) / x) / std::sqrt(x)),                                \
    UnaryTopology::Chained)                                                    \
  X(OP_INV_SQUARE, inv_square, 1.0 / (x * x),                                  \
    -(std::isfinite(x * x * x) && x * x * x != 0.0                             \
          ? (2.0 * seed) / (x * x * x)                                         \
          : (((2.0 * seed) / x) / x) / x),                                     \
    UnaryTopology::Chained)                                                    \
  X(OP_LOG1M_EXP, log1m_exp, stan::math::log1m_exp(x),                         \
    -(seed / std::expm1(-x)), UnaryTopology::Chained)                          \
  X(OP_LOG1P_EXP, log1p_exp, stan::math::log1p_exp(x),                         \
    seed* stan::math::inv_logit(x), UnaryTopology::Chained)                    \
  X(OP_LOG_INV_LOGIT, log_inv_logit, stan::math::log_inv_logit(x),             \
    seed* stan::math::inv_logit(-x), UnaryTopology::Chained)                   \
  X(OP_LOG1M_INV_LOGIT, log1m_inv_logit, stan::math::log1m_inv_logit(x),       \
    seed * -stan::math::inv_logit(x), UnaryTopology::Chained)                  \
  X(OP_INV_CLOGLOG, inv_cloglog, -std::expm1(-std::exp(x)),                    \
    seed* std::exp(x - std::exp(x)), UnaryTopology::Chained)                   \
  X(OP_SIN, sin, std::sin(x), seed* std::cos(x), UnaryTopology::Chained)       \
  X(OP_COS, cos, std::cos(x), -(seed * std::sin(x)), UnaryTopology::Chained)   \
  X(OP_TAN, tan, std::tan(x), seed * (1.0 + y * y), UnaryTopology::Chained)    \
  X(OP_ASIN, asin, std::asin(x), seed / std::sqrt((1.0 - x) * (1.0 + x)),      \
    UnaryTopology::Chained)                                                    \
  X(OP_ACOS, acos, std::acos(x), -(seed / std::sqrt((1.0 - x) * (1.0 + x))),   \
    UnaryTopology::Chained)                                                    \
  X(OP_ATAN, atan, std::atan(x),                                               \
    std::isfinite(x* x) ? seed / (1.0 + (x * x)) : (seed / x) / x,             \
    UnaryTopology::Chained)                                                    \
  X(OP_SINH, sinh, std::sinh(x), seed* std::cosh(x), UnaryTopology::Chained)   \
  X(OP_COSH, cosh, std::cosh(x), seed* std::sinh(x), UnaryTopology::Chained)   \
  X(OP_ASINH, asinh, std::asinh(x), seed / std::hypot(x, 1.0),                 \
    UnaryTopology::Chained)                                                    \
  X(OP_ACOSH, acosh, stan::math::acosh(x),                                     \
    seed / (std::sqrt(x - 1.0) * std::sqrt(x + 1.0)), UnaryTopology::Chained)  \
  X(OP_ATANH, atanh, stan::math::atanh(x), seed / ((1.0 - x) * (1.0 + x)),     \
    UnaryTopology::Chained)                                                    \
  X(OP_CBRT, cbrt, std::cbrt(x), seed / ((3.0 * y) * y),                       \
    UnaryTopology::Chained)                                                    \
  X(OP_EXP2, exp2, std::exp2(x), (seed * y) * stan::math::LOG_TWO,             \
    UnaryTopology::Chained)                                                    \
  X(OP_LOG2, log2, stan::math::log2(x), seed / (stan::math::LOG_TWO * x),      \
    UnaryTopology::Chained)                                                    \
  X(OP_LOG10, log10, std::log10(x), seed / (stan::math::LOG_TEN * x),          \
    UnaryTopology::Chained)                                                    \
  /* Phi_approx's value is written out rather than called, because Math's */   \
  /* two overloads disagree: the double one cubes with pow(x, 3.0), the   */   \
  /* var one with x * x * x, and those round differently. The var one is  */   \
  /* what a parameter reaches in CmdStan and what every route here has to */   \
  /* agree with, so it is the one spelled.                                */   \
  X(OP_PHI_APPROX, Phi_approx,                                                 \
    stan::math::inv_logit(0.07056 * x * (x * x) + 1.5976 * x),                 \
    (logistic_slope(0.07056 * x * (x * x) + 1.5976 * x, y) == 0.0              \
         ? 0.0                                                                 \
         : seed * (logistic_slope(0.07056 * x * (x * x) + 1.5976 * x, y) *     \
                   (3.0 * 0.07056 * (x * x) + 1.5976))),                       \
    UnaryTopology::Chained)                                                    \
  X(OP_INV_ERFC, inv_erfc, stan::math::inv_erfc(x),                            \
    -(seed * std::exp(stan::math::LOG_SQRT_PI - stan::math::LOG_TWO + y * y)), \
    UnaryTopology::Chained)                                                    \
  X(OP_LAMBERT_W0, lambert_w0, stan::math::lambert_w0(x),                      \
    seed / (x + std::exp(y)), UnaryTopology::Chained)                          \
  X(OP_LAMBERT_WM1, lambert_wm1, stan::math::lambert_wm1(x),                   \
    seed / (x + std::exp(y)), UnaryTopology::Chained)                          \
  X(OP_STD_NORMAL_LOG_QF, std_normal_log_qf, stan::math::std_normal_log_qf(x), \
    (std::isinf(x) && x < 0.0                                                  \
         ? 0.0                                                                 \
         : seed * std::exp(x - stan::math::std_normal_lpdf(y))),               \
    UnaryTopology::Chained)                                                    \
  X(OP_TGAMMA, tgamma, stan::math::tgamma(x),                                  \
    (seed * y) * stan::math::digamma(x), UnaryTopology::Chained)               \
  X(OP_ABS, abs, std::fabs(x),                                                 \
    x < 0.0   ? -seed                                                          \
    : x > 0.0 ? seed                                                           \
              : std::numeric_limits<double>::quiet_NaN(),                      \
    UnaryTopology::Nonzero)                                                    \
  X(OP_FLOOR, floor, std::floor(x), 0.0, UnaryTopology::Disconnected)          \
  X(OP_CEIL, ceil, std::ceil(x), 0.0, UnaryTopology::Disconnected)             \
  X(OP_ROUND, round, std::round(x), 0.0, UnaryTopology::Disconnected)          \
  X(OP_TRUNC, trunc, std::trunc(x), 0.0, UnaryTopology::Disconnected)          \
  X(OP_STEP, step, x < 0 ? 0.0 : 1.0, 0.0, UnaryTopology::Disconnected)

// Two-argument scalar math: opcode, language name, stan-math function.
// Unlike the unary list, no hand-written derivative: the kernel evaluates
// stan-math's own var overload on a nested tape, so the value and every
// partial are the reference's by construction. That trade is deliberate --
// these are long-tail functions (lchoose alone has a stability recursion
// and five gradient edge cases), and a transcription error here is exactly
// the class of bug the conformance sweep exists to catch. The language
// name feeds the lowering table and the MIR interpreter; lchoose is
// stanc3's name for stan-math's binomial_coefficient_log.
#define STANLI_SCALAR_BINARY_LIST(X)                                        \
  X(OP_ATAN2, atan2, atan2)                                                 \
  X(OP_BETA_FN, beta, beta)                                                 \
  X(OP_FDIM, fdim, fdim)                                                    \
  X(OP_FMAX, fmax, fmax)                                                    \
  X(OP_FMIN, fmin, fmin)                                                    \
  X(OP_FMOD, fmod, fmod)                                                    \
  X(OP_GAMMA_P, gamma_p, gamma_p)                                           \
  X(OP_GAMMA_Q, gamma_q, gamma_q)                                           \
  X(OP_HYPOT, hypot, hypot)                                                 \
  X(OP_HYPERGEOMETRIC_1F0, hypergeometric_1F0, hypergeometric_1F0)          \
  X(OP_LBETA, lbeta, lbeta)                                                 \
  X(OP_LCHOOSE, lchoose, binomial_coefficient_log)                          \
  X(OP_LMULTIPLY, lmultiply, lmultiply)                                     \
  X(OP_LOG_FALLING_FACTORIAL, log_falling_factorial, log_falling_factorial) \
  X(OP_LOG_INV_LOGIT_DIFF, log_inv_logit_diff, log_inv_logit_diff)          \
  X(OP_LOG_MODIFIED_BESSEL_1, log_modified_bessel_first_kind,               \
    log_modified_bessel_first_kind)                                         \
  X(OP_LOG_RISING_FACTORIAL, log_rising_factorial, log_rising_factorial)    \
  X(OP_OWENS_T, owens_t, owens_t)

// Two-argument scalar math where one argument is an INT. Stan vectorizes
// these exactly like the list above, but stan-math's overloads take the
// order/count/exponent as `int`, not as a promoted double, so they cannot
// ride the var,var kernel: the int side is bound as an int on both the
// forward and the reverse call, and only the real side has a derivative.
// Split by which position the int occupies, because that is the only thing
// the two kernels differ in.
#define STANLI_SCALAR_BINARY_INT_FIRST_LIST(X)            \
  X(OP_BESSEL_1, bessel_first_kind, bessel_first_kind)    \
  X(OP_BESSEL_2, bessel_second_kind, bessel_second_kind)  \
  X(OP_MODIFIED_BESSEL_1, modified_bessel_first_kind,     \
    modified_bessel_first_kind)                           \
  X(OP_MODIFIED_BESSEL_2, modified_bessel_second_kind,    \
    modified_bessel_second_kind)                          \
  X(OP_BINARY_LOG_LOSS, binary_log_loss, binary_log_loss) \
  X(OP_LMGAMMA, lmgamma, lmgamma)

#define STANLI_SCALAR_BINARY_INT_SECOND_LIST(X)                 \
  X(OP_FALLING_FACTORIAL, falling_factorial, falling_factorial) \
  X(OP_RISING_FACTORIAL, rising_factorial, rising_factorial)    \
  X(OP_LDEXP, ldexp, ldexp)

// Two integer arguments and an integer result. Values still travel through
// graph/register double slots, but the kernel converts both operands back to
// their declared integer type and has no reverse pass.
#define STANLI_SCALAR_BINARY_INTEGER_LIST(X) X(OP_CHOOSE, choose, choose)

// Ops that only graph passes emit, never lowering. They sit before the
// accelerated list, which the executor recognizes by its first opcode.
// OP_FUSED_GLM_GATHER: fuse_glm_gather (stanlir_fuse_glm.hpp).
// OP_SPECIAL_ELEMENTWISE: vectorize_unary (stanlir_passes.cpp), a StanLIR
// log_sum_exp, log_diff_exp, multiply_log or log_mix on containers.
#define STANLI_PASS_OPCODE_LIST(X) \
  X(OP_FUSED_GLM_GATHER)           \
  X(OP_SPECIAL_ELEMENTWISE)        \
  X(OP_SLIDING_SUM)                \
  X(OP_POW_INT)                    \
  X(OP_PAR_FOR)

// The large-size forms of dense kernels, which call the system BLAS and
// LAPACK in a STANLI_ACCELERATE build (stanli/dense_blas.hpp). Only
// accelerate_dense_ops emits them, and only in that build. Last, so that the
// other opcodes keep their numbers.
#define STANLI_ACCELERATED_OPCODE_LIST(X) \
  X(OP_GEMM_BLAS)                         \
  X(OP_MATVEC_BLAS)                       \
  X(OP_CHOLESKY_BLAS)                     \
  X(OP_MULTI_NORMAL_CHOL_LPDF_BLAS)       \
  X(OP_MULTI_NORMAL_LPDF_BLAS)            \
  X(OP_NORMAL_ID_GLM_LPDF_BLAS)

// Every opcode list, in enum order, named once. The enum and the name
// table both expand this, so a list added to one cannot be forgotten in
// the other. PLAIN takes (name), DENSITY takes (code, fn, n) and, for a
// density but not a distribution function, the tier, UNARY takes (code, fn,
// value, delta, topology).
#define STANLI_ALL_OPCODES(PLAIN, DENSITY, UNARY) \
  STANLI_OPCODE_LIST(PLAIN)                       \
  STANLI_SCALAR_DENSITY_LIST(DENSITY)             \
  STANLI_INT_DENSITY_LIST(DENSITY)                \
  STANLI_SCALAR_CDF_LIST(DENSITY)                 \
  STANLI_INT_CDF_LIST(DENSITY)                    \
  STANLI_TWO_INT_CDF_LIST(DENSITY)                \
  STANLI_TAIL_CDF_LIST(DENSITY)                   \
  STANLI_TAIL_INT_CDF_LIST(DENSITY)               \
  STANLI_SCALAR_UNARY_LIST(UNARY)                 \
  STANLI_PASS_OPCODE_LIST(PLAIN)                  \
  STANLI_ACCELERATED_OPCODE_LIST(PLAIN)

enum Opcode : uint16_t {
  OP_NONE_ = 0,
#define STANLI_OPCODE_ENUM(name) name,
#define STANLI_DENSITY_ENUM(code, fn, ...) code,
#define STANLI_UNARY_ENUM(code, fn, value, delta, topology) code,
  STANLI_ALL_OPCODES(STANLI_OPCODE_ENUM, STANLI_DENSITY_ENUM, STANLI_UNARY_ENUM)
#undef STANLI_OPCODE_ENUM
#undef STANLI_DENSITY_ENUM
#undef STANLI_UNARY_ENUM
      OP_COUNT_
};

// Value buffers a registered kernel's backward may read.  This is separate
// from adjoint activity: a backward can route an adjoint through an input
// without reading that input's primal value.  Unknown opcodes deliberately
// claim every input and both outputs, so consumers may only discard a value
// after recognizing the exact registered backward function as well.
struct BackwardPrimalReads {
  static constexpr uint8_t kAllInputs = 0x3fu;
  static constexpr uint8_t kAllOutputs = 0x03u;
  uint8_t input_mask = kAllInputs;
  uint8_t output_mask = kAllOutputs;

  constexpr bool input(int i) const {
    return i < 0 || i >= 6 || (input_mask & (uint8_t)(1u << i)) != 0;
  }
  constexpr bool output(int i = 0) const {
    return i < 0 || i >= 2 || (output_mask & (uint8_t)(1u << i)) != 0;
  }
  constexpr bool none() const { return input_mask == 0 && output_mask == 0; }
};

using BackwardPrimalReadFn = BackwardPrimalReads (*)(uint8_t variant);

// Contracts are registered beside the implementation they describe. These
// callbacks accept the variant even where today's implementation has one
// rule for every variant.
constexpr BackwardPrimalReads backward_reads_none(uint8_t variant) {
  (void)variant;
  return BackwardPrimalReads{0, 0};
}

constexpr BackwardPrimalReads backward_reads_in0_only(uint8_t variant) {
  (void)variant;
  return BackwardPrimalReads{0x01u, 0};
}

constexpr BackwardPrimalReads backward_reads_in1_only(uint8_t variant) {
  (void)variant;
  return BackwardPrimalReads{0x02u, 0};
}

constexpr BackwardPrimalReads backward_reads_out0_only(uint8_t variant) {
  (void)variant;
  return BackwardPrimalReads{0, 0x01u};
}

constexpr BackwardPrimalReads backward_reads_inputs_only(uint8_t variant) {
  (void)variant;
  return BackwardPrimalReads{BackwardPrimalReads::kAllInputs, 0};
}

// Opt-in facts that the StanLIR rewrites (stanlir_collapse.cpp,
// stanlir_passes.cpp) share. An unknown or new opcode has none. The
// kMergeable traits mark opcodes whose scalar calls a pass may merge into
// one vector call.
namespace op_trait {
constexpr uint8_t kMergeableDensity = 1 << 0;
constexpr uint8_t kMergeableIdataDensity = 1 << 1;
constexpr uint8_t kMergeableAnyDensity =
    kMergeableDensity | kMergeableIdataDensity;
constexpr uint8_t kWidenable = 1 << 2;
// Backward reads adjoints/scratch only, never input or output value buffers.
constexpr uint8_t kBackwardValueFree = 1 << 3;
constexpr uint8_t kVariantGrouped = 1 << 4;
// Immutable payload with no slot ids; the op may be treated as reading all of
// each input.
constexpr uint8_t kWholeInputPayload = 1 << 5;
// Bilinear 2-input op whose backward reads in[1] only when in[0] receives an
// adjoint, reads in[0] only when in[1] receives an adjoint, and never reads
// output value buffers.
constexpr uint8_t kBilinearPrimalReads = 1 << 6;
}  // namespace op_trait

// Immediates after a kMergeableIdataDensity op's outcomes: the vectorized
// layout's header (density_layout.hpp), identical in every scalar lane.
constexpr int64_t outcome_idata_header(uint16_t opcode) {
  return (opcode == OP_ORDERED_LOGISTIC_LPMF ||
          opcode == OP_ORDERED_PROBIT_LPMF)
             ? 3
             : 0;
}

constexpr uint8_t op_traits(uint16_t opcode) {
  switch (opcode) {
    // Every real-argument lpdf in the scalar list has the same summed and
    // elementwise density_fwd_v contract. Generate the rewrite trait from
    // that list too, so adding a scalar kernel cannot leave the vectorizing
    // passes silently narrower. Ordered/vector-argument and special
    // density shapes live outside this list and remain excluded.
#define STANLI_SCALAR_DENSITY_TRAIT(code, fn, arity, tier) case code:
    STANLI_SCALAR_DENSITY_LIST(STANLI_SCALAR_DENSITY_TRAIT)
#undef STANLI_SCALAR_DENSITY_TRAIT
    return op_trait::kMergeableDensity;

    // Integer-outcome lpmfs whose scalar-lane idata can be concatenated.
    // ordered_logistic and ordered_probit carry outcomes followed by a shared
    // cutpoint header (outcome_idata_header).
    case OP_ORDERED_LOGISTIC_LPMF:
    case OP_ORDERED_PROBIT_LPMF:
    case OP_BERNOULLI_LPMF:
    case OP_BERNOULLI_LOGIT_LPMF:
    case OP_POISSON_LPMF:
    case OP_POISSON_LOG_LPMF:
    case OP_NEG_BINOMIAL_2_LPMF:
    // Two integer groups rather than one, so their lanes concatenate group by
    // group.
    case OP_BINOMIAL_LPMF:
    case OP_BINOMIAL_LOGIT_LPMF:
    case OP_BETA_BINOMIAL_LPMF:
#define STANLI_INT_DENSITY_TRAIT(code, fn, nreal, tier) case code:
      STANLI_INT_DENSITY_LIST(STANLI_INT_DENSITY_TRAIT)
#undef STANLI_INT_DENSITY_TRAIT
      return op_trait::kMergeableIdataDensity;

    // Native mixture kernels both widen lane-wise and stash all partials
    // needed by reverse mode, so their backward does not reread inputs.
    case OP_LOG_MIX:
    case OP_LSE2:
      return op_trait::kWidenable | op_trait::kBackwardValueFree;

    case OP_ADD:
    case OP_SUB:
    case OP_NEG:
      return op_trait::kWidenable | op_trait::kBackwardValueFree;

    case OP_MUL:
      return op_trait::kWidenable | op_trait::kBilinearPrimalReads;

    case OP_GEMM:
    case OP_GEMM_BLAS:
    case OP_MATVEC:
    case OP_MATVEC_BLAS:
    case OP_DIAG_MULTIPLY:
    case OP_GROUP_DOT:
      return op_trait::kBilinearPrimalReads;

    // A comparison and a select of two already-computed values. Both take
    // every mix of len-1 and len-n operands, so scalar lanes widen to one
    // elementwise op. The select's backward reads its condition, so it is
    // not value-free.
    case OP_COMPARE:
    case OP_SELECT:
      return op_trait::kWidenable;

    // Shape-dispatched elementwise ops that can widen scalar lanes in place.
    case OP_DIV:
    case OP_POW:
    case OP_FMA:
    case OP_EXPV:
    case OP_LOGV:
    case OP_INV_LOGIT:
    case OP_SQRT:
    case OP_SQUARE:
    case OP_LOG1M:
    case OP_TANHV:
#define STANLI_SCALAR_UNARY_WIDENABLE(code, fn, value, delta, topology) \
  case code:
      STANLI_SCALAR_UNARY_LIST(STANLI_SCALAR_UNARY_WIDENABLE)
#undef STANLI_SCALAR_UNARY_WIDENABLE
#define STANLI_SCALAR_BINARY_WIDENABLE(code, fn, name) case code:
      STANLI_SCALAR_BINARY_LIST(STANLI_SCALAR_BINARY_WIDENABLE)
#undef STANLI_SCALAR_BINARY_WIDENABLE
      return op_trait::kWidenable;

    // Backward routes adjoints without rereading input OR output values. This
    // permits a later destructive update to reuse an input buffer, and a
    // store-produced output to become the next update's base.
    case OP_ADD_N:
    case OP_SUM_VEC:
    case OP_MEAN:
    case OP_SD:
    case OP_VARIANCE:
    case OP_REP_VEC:
    case OP_CONCAT2:
    case OP_REP_MAT:
    case OP_CUMSUM:
    case OP_SORT_ASC:
    case OP_SORT_DESC:
    case OP_ORDERING:
    case OP_TRANSPOSE:
    case OP_DIAG_MATRIX:
    case OP_ADD_DIAG:
    case OP_TRACE:
    case OP_INDEX:
    case OP_SLICE:
    case OP_SLICE_STRIDED:
    case OP_GATHER:
    case OP_SET_INDEX:
    case OP_SET_INDEX_INPLACE:
    case OP_SET_SLICE:
    case OP_SET_SLICE_INPLACE:
    case OP_SET_SLICE_STRIDED:
    case OP_SET_SLICE_STRIDED_INPLACE:
    case OP_LOG_SUM_EXP:
    case OP_LOG_SUM_EXP_ROWS:
    case OP_LOG_DIFF_EXP:
    case OP_SUM_ROWS:
    case OP_SEGMENT_SUM:
    case OP_SLIDING_SUM:
      return op_trait::kBackwardValueFree;

    case OP_PROD_VEC:
      return op_trait::kVariantGrouped;

    case OP_EXTREMA_VEC:
      return op_trait::kVariantGrouped | op_trait::kBackwardValueFree;

    case OP_CHECK_LOWER:
    case OP_CHECK_UPPER:
    case OP_CHECK_MATCHING_DIMS:
    case OP_CHECK_LUB_FREE:
      return op_trait::kWholeInputPayload;
    default:
      return 0;
  }
}

constexpr bool has_op_trait(uint16_t opcode, uint8_t trait) {
  return (op_traits(opcode) & trait) != 0;
}

// Ops no rewrite may run a different number of times than the program says.
// A merged print prints once, a hoisted draw returns the same number twice,
// and a folded check throws at compile time. OP_CATEGORICAL remains a boundary
// because its runtime outcome checks must run as written; its call contract
// itself is comparable in the variant byte.
constexpr bool is_effectful_op(uint16_t opcode) {
  switch (opcode) {
    case OP_CHECK_STRUCTURED:
    case OP_CHECK_MATCHING_DIMS:
    case OP_CHECK_LOWER:
    case OP_CHECK_UPPER:
    case OP_CHECK_OFFSET_MULTIPLIER:
    case OP_CHECK_LUB_FREE:
    case OP_CATEGORICAL:
    case OP_ALL_INTEGER_DENSITY:
    case OP_RUNTIME_INT_DENSITY:
    case OP_RNG:
    case OP_PRINT:
    case OP_REJECT:
    case OP_REDUCE_SUM:
    case OP_PAR_FOR:
      return true;
    default:
      return false;
  }
}

// "OP_NORMAL_LPDF" for a known opcode, "OP_?" otherwise. Diagnostics and
// tooling only; never on a hot path.
const char* opcode_name(uint16_t opcode);

// OP_VARIANCE's variant: the argument is a std::vector<var> in CmdStan (an
// autodiff array), for which Stan Math names the empty argument "v" where
// its Eigen overloads say "m".
inline constexpr uint8_t kVarianceOfVarArray = 1;

// OP_GP_COV's variant selects the covariance function.
enum GpCov : uint8_t {
  kGpExpQuad,
  kGpMatern32,
  kGpMatern52,
  kGpExponential,
  kGpPeriodic,
};

inline std::optional<GpCov> gp_cov_family(std::string_view name) {
  if (name == "gp_exp_quad_cov") return kGpExpQuad;
  if (name == "gp_matern32_cov") return kGpMatern32;
  if (name == "gp_matern52_cov") return kGpMatern52;
  if (name == "gp_exponential_cov") return kGpExponential;
  if (name == "gp_periodic_cov") return kGpPeriodic;
  return std::nullopt;
}

// OP_GP_COV's variant byte: the covariance function, whether the length
// scale is an array with one entry per input dimension (Stan Math's
// std::vector overloads, which divide each dimension by its own scale), and
// whether the call is the cross-covariance form with a second location
// array. Only the exp-quad, Matern and exponential functions have the
// per-dimension form.
struct GpCovMode {
  GpCov family = kGpExpQuad;
  bool per_dimension = false;
  bool cross = false;

  static constexpr uint8_t kPerDimensionBit = 1u << 7;
  static constexpr uint8_t kCrossBit = 1u << 6;

  constexpr uint8_t byte() const {
    return (uint8_t)(family | (per_dimension ? kPerDimensionBit : 0u) |
                     (cross ? kCrossBit : 0u));
  }
  static constexpr GpCovMode of(uint8_t byte) {
    return {(GpCov)(byte & ~(kPerDimensionBit | kCrossBit)),
            (byte & kPerDimensionBit) != 0, (byte & kCrossBit) != 0};
  }
};

// OP_GP_COV's inputs are the locations (one array, or two for the cross
// form), then this many hyperparameters (sigma, the length scale and, for
// the periodic kernel, the period), then, for the square form only, an
// optional scalar that adds to every diagonal entry. Each hyperparameter is
// one input; a per-dimension length scale is one input of D values.
inline int gp_cov_hyperparameters(GpCov family) {
  return family == kGpPeriodic ? 3 : 2;
}
inline int gp_cov_first_hyperparameter(GpCovMode mode) {
  return mode.cross ? 2 : 1;
}
inline int gp_cov_jitter_input(GpCov family) {
  return 1 + gp_cov_hyperparameters(family);
}
inline bool gp_cov_has_jitter(GpCovMode mode, int n_in) {
  return !mode.cross && n_in > gp_cov_jitter_input(mode.family);
}

struct Kernel {
  // Reads ctx.in values, writes ctx.out, may stash partials in ctx.scratch.
  void (*forward)(KernelCtx&) = nullptr;
  // Reads ctx.out_adj / out_adj_vec (+ values, scratch), accumulates into
  // ctx.in_adj entries whose data is non-null.
  void (*backward)(KernelCtx&) = nullptr;
  // Scratch doubles needed, given bound slot shapes. Null means zero.
  int64_t (*scratch_size)(const Op&, const Slot* slots) = nullptr;
  // Optional mutable state, created once per runner and kernel site. The
  // site's udata remains immutable and safely shared by runner copies.
  KernelState* (*make_state)(const Op&, const Slot* slots) = nullptr;
  // Null is the conservative default: backward may read every primal. The
  // callback lives on the registered implementation so replacing a kernel
  // cannot accidentally inherit an opcode-only promise.
  BackwardPrimalReadFn primal_reads = nullptr;
  // Diagnostic description owned by this implementation, not the opcode.
  // Unclassified is intentional: missing metadata never proves tape freedom.
  const char* derivative_mechanism = "unclassified";
  CachedMicroFn cached_micro = nullptr;
  // The scalar forward as one micro-op (kernel_types.hpp); null for none.
  CachedFwdMicroFn fwd_micro = nullptr;
  // The forward and backward that fwd_micro and cached_micro describe. A
  // caller that replaces only `forward` or `backward` in a copy of an entry
  // keeps the old description; comparing these exposes the mismatch.
  void (*fwd_micro_forward)(KernelCtx&) = nullptr;
  void (*cached_micro_backward)(KernelCtx&) = nullptr;
  // A row-separable kernel (row_kernel.hpp) declares its rows and cost per
  // row from a call's idata and input lengths; its forward and backward cut
  // the rows by row_plan of the same. Null for every other kernel.
  RowCost (*row_cost)(const int* idata, int64_t n_idata, const int64_t* in_len,
                      int n_in) = nullptr;
};

inline Kernel with_cached_micro(Kernel k, CachedMicroFn micro) {
  k.cached_micro = micro;
  k.cached_micro_backward = k.backward;
  return k;
}

inline Kernel with_fwd_micro(Kernel k, CachedFwdMicroFn micro) {
  k.fwd_micro = micro;
  k.fwd_micro_forward = k.forward;
  return k;
}

inline BackwardPrimalReads backward_primal_reads(const Kernel* kernel,
                                                 uint8_t variant) {
  return kernel && kernel->primal_reads ? kernel->primal_reads(variant)
                                        : BackwardPrimalReads{};
}

// The most common Kernel::scratch_size shape: one scratch double per
// element of every input.
inline int64_t sum_in_lens(const Op& op, const Slot* slots) {
  int64_t t = 0;
  for (int i = 0; i < op.n_in; ++i) t += slots[op.in[i]].len;
  return t;
}

// The table entry itself. Tests assign through it to swap a kernel.
Kernel& kernel(uint16_t opcode);
// Called from ensure_registered() in kernel_registry.cpp. Throws
// std::logic_error if the opcode already has a kernel.
void register_kernel(uint16_t opcode, Kernel k);

// The registered kernel for an opcode, or null. Registers the built-in
// kernels on first use, so it is safe from lowering, which runs before
// any Executor exists.
const Kernel* find_kernel(uint16_t opcode);

}  // namespace stanli

#endif
