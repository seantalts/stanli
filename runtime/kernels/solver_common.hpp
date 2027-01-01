// Internal helpers shared by solver kernels (ODE, DAE, algebra, quadrature).
#ifndef STANLI_KERNELS_SOLVER_COMMON_HPP
#define STANLI_KERNELS_SOLVER_COMMON_HPP

#include <stanli/optable.hpp>

#include <stan/math/prim/err/check_flag_sundials.hpp>

#include <cvodes/cvodes.h>
#include <nvector/nvector_serial.h>
#include <sunlinsol/sunlinsol_dense.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli {

namespace solver_detail {

template <size_t Remaining, size_t Bit, bool... Bits, typename F>
decltype(auto) dispatch_bool_mask_impl(uint8_t mask, F&& fn) {
  if constexpr (Remaining == 0) {
    return std::forward<F>(fn)(std::bool_constant<Bits>{}...);
  } else {
    if ((mask & (uint8_t{1} << Bit)) != 0) {
      return dispatch_bool_mask_impl<Remaining - 1, Bit + 1, Bits..., true>(
          mask, std::forward<F>(fn));
    }
    return dispatch_bool_mask_impl<Remaining - 1, Bit + 1, Bits..., false>(
        mask, std::forward<F>(fn));
  }
}

}  // namespace solver_detail

// Captures an exception raised inside a C SUNDIALS callback (which must return
// -1 rather than unwind C frames) and rethrows it after the solver returns.
struct CallbackError {
  std::exception_ptr err;

  void clear() noexcept { err = nullptr; }

  template <typename Fn>
  int guard(Fn&& fn) noexcept {
    try {
      fn();
      return 0;
    } catch (...) {
      err = std::current_exception();
      return -1;
    }
  }

  void rethrow() {
    if (err) {
      std::exception_ptr e = std::move(err);
      err = nullptr;
      std::rethrow_exception(e);
    }
  }
};

// Runtime-to-compile-time dispatch over an N-bit boolean activity mask.
// Invokes fn(std::bool_constant<B0>{}, ..., std::bool_constant<B_{N-1}>{}).
template <size_t N, typename F>
decltype(auto) dispatch_bool_mask(uint8_t mask, F&& fn) {
  return solver_detail::dispatch_bool_mask_impl<N, 0>(mask,
                                                      std::forward<F>(fn));
}

// Dense Jacobian scratch size (out.len * sum(in[begin_in..end_in).len)) for
// solver kernels that stash forward sensitivities for reverse-mode pullback.
inline int64_t jacobian_scratch(const KernelShape& shape, int begin_in,
                                int end_in, bool active) {
  if (!active) return 0;
  int64_t width = 0;
  for (int k = begin_in; k < end_in; ++k) width += shape.in_len[k];
  return shape.out_len * width;
}

// Reverse-mode vector-Jacobian product for solver kernels. Preserves exact
// reverse-row accumulation order (o = out.len - 1 down to 0). Bit (k -
// begin_in) of active_mask controls whether input k receives adjoints.
inline void scatter_jacobian_bwd(const KernelCtx& ctx, int begin_in, int end_in,
                                 uint8_t active_mask) {
  if (active_mask == 0) return;
  bool any_dest = false;
  int64_t offsets[sizeof(ctx.in) / sizeof(ctx.in[0])] = {};
  int64_t width = 0;
  for (int k = begin_in; k < end_in; ++k) {
    offsets[k] = width;
    width += ctx.in[k].len;
    if ((active_mask & (uint8_t{1} << (k - begin_in))) != 0 &&
        ctx.in_adj[k].data != nullptr) {
      any_dest = true;
    }
  }
  if (!any_dest) return;
  const double* J = ctx.scratch;
  const double* out_adj_vec = ctx.out_adj_vec.data;
  for (int64_t o = ctx.out.len; o-- > 0;) {
    const double adj = out_adj_vec ? out_adj_vec[o] : ctx.out_adj;
    const double* row = J + o * width;
    for (int k = begin_in; k < end_in; ++k) {
      if ((active_mask & (uint8_t{1} << (k - begin_in))) == 0 ||
          ctx.in_adj[k].data == nullptr)
        continue;
      const int64_t len = ctx.in[k].len;
      const double* src = row + offsets[k];
      double* dst = ctx.in_adj[k].data;
      for (int64_t i = 0; i < len; ++i) dst[i] += adj * src[i];
    }
  }
}

// The optional inputs that Stan Math's cvodes_set_options gives every CVODES
// solve (in its reverse-mode cvodes_utils.hpp), with its checks.
inline void set_cvodes_options(void* cvodes_mem, long max_num_steps) {
  using stan::math::cvodes_check;
  CHECK_CVODES_CALL(CVodeSetMaxNumSteps(cvodes_mem, max_num_steps));
  double init_step = 0;
  CHECK_CVODES_CALL(CVodeSetInitStep(cvodes_mem, init_step));
  long max_err_test_fails = 20;  // NOLINT(runtime/int)
  CHECK_CVODES_CALL(CVodeSetMaxErrTestFails(cvodes_mem, max_err_test_fails));
  long max_conv_fails = 50;  // NOLINT(runtime/int)
  CHECK_CVODES_CALL(CVodeSetMaxConvFails(cvodes_mem, max_conv_fails));
}

namespace solver_detail {

inline int fixed_dense_setup_1(SUNLinearSolver S, SUNMatrix A) {
  if (!A || !S) return SUNLS_MEM_NULL;
  auto* c = static_cast<SUNLinearSolverContent_Dense>(S->content);
  if (SUNMatGetID(A) != SUNMATRIX_DENSE) {
    c->last_flag = SUNLS_ILL_INPUT;
    return SUNLS_ILL_INPUT;
  }
  double* d = SM_DATA_D(A);
  if (!d) {
    c->last_flag = SUNLS_MEM_FAIL;
    return SUNLS_MEM_FAIL;
  }
  if (d[0] == 0.0) {
    c->last_flag = 1;
    return SUNLS_LUFACT_FAIL;
  }
  c->last_flag = 0;
  return SUNLS_SUCCESS;
}

inline int fixed_dense_solve_1(SUNLinearSolver S, SUNMatrix A, N_Vector x,
                               N_Vector b, realtype) {
  if (!A || !S || !x || !b) return SUNLS_MEM_NULL;
  auto* c = static_cast<SUNLinearSolverContent_Dense>(S->content);
  NV_DATA_S(x)[0] = NV_DATA_S(b)[0] / SM_DATA_D(A)[0];
  c->last_flag = SUNLS_SUCCESS;
  return SUNLS_SUCCESS;
}

inline int fixed_dense_setup_2(SUNLinearSolver S, SUNMatrix A) {
  if (!A || !S) return SUNLS_MEM_NULL;
  auto* c = static_cast<SUNLinearSolverContent_Dense>(S->content);
  if (SUNMatGetID(A) != SUNMATRIX_DENSE) {
    c->last_flag = SUNLS_ILL_INPUT;
    return SUNLS_ILL_INPUT;
  }
  double* d = SM_DATA_D(A);
  sunindextype* p = c->pivots;
  if (!d || !p) {
    c->last_flag = SUNLS_MEM_FAIL;
    return SUNLS_MEM_FAIL;
  }
  double a00 = d[0], a10 = d[1], a01 = d[2], a11 = d[3];
  const sunindextype l = (std::fabs(a10) > std::fabs(a00)) ? 1 : 0;
  p[0] = l;
  if ((l ? a10 : a00) == 0.0) {
    c->last_flag = 1;
    return SUNLS_LUFACT_FAIL;
  }
  if (l != 0) {
    std::swap(a00, a10);
    std::swap(a01, a11);
  }
  a10 *= (1.0 / a00);
  if (a01 != 0.0) a11 -= a01 * a10;
  p[1] = 1;
  d[0] = a00;
  d[1] = a10;
  d[2] = a01;
  d[3] = a11;
  if (a11 == 0.0) {
    c->last_flag = 2;
    return SUNLS_LUFACT_FAIL;
  }
  c->last_flag = 0;
  return SUNLS_SUCCESS;
}

inline int fixed_dense_solve_2(SUNLinearSolver S, SUNMatrix A, N_Vector x,
                               N_Vector b, realtype) {
  if (!A || !S || !x || !b) return SUNLS_MEM_NULL;
  auto* c = static_cast<SUNLinearSolverContent_Dense>(S->content);
  const double* d = SM_DATA_D(A);
  const sunindextype* p = c->pivots;
  const double* bv = NV_DATA_S(b);
  double b0 = bv[0], b1 = bv[1];
  if (p[0] != 0) std::swap(b0, b1);
  b1 -= d[1] * b0;
  b1 /= d[3];
  b0 -= d[2] * b1;
  b0 /= d[0];
  double* xv = NV_DATA_S(x);
  xv[0] = b0;
  xv[1] = b1;
  c->last_flag = SUNLS_SUCCESS;
  return SUNLS_SUCCESS;
}

}  // namespace solver_detail

// Replace SUNLinSol_Dense setup/solve with fixed-size IEEE-754 routines for
// 1x1 and 2x2 dense systems (avoiding generic GETRF/GETRS loop overhead).
// 1x1 is bit-identical everywhere; 2x2 uses the exact same pivot rule and
// operation order under -ffp-contract=off (bit-identical where sundials has no
// FMA contraction, and within a few ULPs on targets where sundials_dense.c is
// compiled with implicit FP contraction).
inline void use_fixed_dense_linsol(SUNLinearSolver ls, sunindextype n) {
  if (!ls || !ls->ops || SUNLinSolGetID(ls) != SUNLINEARSOLVER_DENSE) return;
  if (n == 1) {
    ls->ops->setup = &solver_detail::fixed_dense_setup_1;
    ls->ops->solve = &solver_detail::fixed_dense_solve_1;
  } else if (n == 2) {
    ls->ops->setup = &solver_detail::fixed_dense_setup_2;
    ls->ops->solve = &solver_detail::fixed_dense_solve_2;
  }
}

namespace solver_detail {

// Contiguous column-major LU triangular solve matching SUNDlsMat_denseGETRS
// with __restrict pointers and hoisted pivot/multiplier registers.
inline int fast_dense_solve_contig(SUNLinearSolverContent_Dense inner,
                                   SUNMatrix A, N_Vector x, N_Vector b) {
  const size_t n = static_cast<size_t>(SM_ROWS_D(A));
  const double* __restrict d = SM_DATA_D(A);
  const sunindextype* __restrict p = inner->pivots;
  const double* __restrict bv = NV_DATA_S(b);
  double* __restrict xv = NV_DATA_S(x);
  if (!d || !p || !bv || !xv) {
    inner->last_flag = SUNLS_MEM_FAIL;
    return SUNLS_MEM_FAIL;
  }
  if (xv != bv) std::memcpy(xv, bv, n * sizeof(double));
  for (size_t k = 0; k < n; ++k) {
    const size_t pk = static_cast<size_t>(p[k]);
    if (pk != k) std::swap(xv[k], xv[pk]);
  }
  for (size_t k = 0; k + 1 < n; ++k) {
    const double bk = xv[k];
    if (bk != 0.0) {
      const double* __restrict col_k = d + k * n;
      for (size_t i = k + 1; i < n; ++i) xv[i] -= col_k[i] * bk;
    }
  }
  for (size_t k = n - 1; k > 0; --k) {
    const double* __restrict col_k = d + k * n;
    const double bk = xv[k] / col_k[k];
    xv[k] = bk;
    if (bk != 0.0) {
      for (size_t i = 0; i < k; ++i) xv[i] -= col_k[i] * bk;
    }
  }
  xv[0] /= d[0];
  inner->last_flag = SUNLS_SUCCESS;
  return SUNLS_SUCCESS;
}

// ABI-clean wrapper around SUNLinSol_Dense for 3 <= n <= 64. On setup, keeps
// SUNDIALS' exact LU factorization (GETRF) and precomputes reciprocal pivots
// plus compact nonzero column lists for L and U so repeated sensitivity solves
// avoid serial fdiv stalls and zero-entry multiply-adds.
struct FastDenseContent {
  SUNLinearSolver inner = nullptr;
  size_t n = 0;
  bool fast_ok = false;
  std::vector<double> inv_diag;
  std::vector<size_t> l_off;
  std::vector<uint8_t> l_row;
  std::vector<double> l_val;
  std::vector<size_t> u_off;
  std::vector<uint8_t> u_row;
  std::vector<double> u_val;
  std::vector<uint8_t> perm_from;
  std::vector<uint8_t> perm_to;
};

inline SUNLinearSolver_Type fast_dense_gettype(SUNLinearSolver S) {
  return SUNLinSolGetType(static_cast<FastDenseContent*>(S->content)->inner);
}
inline SUNLinearSolver_ID fast_dense_getid(SUNLinearSolver S) {
  return SUNLinSolGetID(static_cast<FastDenseContent*>(S->content)->inner);
}
inline int fast_dense_initialize(SUNLinearSolver S) {
  return SUNLinSolInitialize(static_cast<FastDenseContent*>(S->content)->inner);
}
inline sunindextype fast_dense_lastflag(SUNLinearSolver S) {
  return SUNLinSolLastFlag(static_cast<FastDenseContent*>(S->content)->inner);
}
inline int fast_dense_space(SUNLinearSolver S, long int* lr, long int* li) {
  return SUNLinSolSpace(static_cast<FastDenseContent*>(S->content)->inner, lr,
                        li);
}
inline int fast_dense_setup(SUNLinearSolver S, SUNMatrix A) {
  if (!S || !A) return SUNLS_MEM_NULL;
  auto* fc = static_cast<FastDenseContent*>(S->content);
  fc->fast_ok = false;
  const int rc = SUNLinSolSetup(fc->inner, A);
  if (rc != SUNLS_SUCCESS) return rc;
  const auto* ic =
      static_cast<SUNLinearSolverContent_Dense>(fc->inner->content);
  const size_t n = fc->n;
  const double* d = SM_DATA_D(A);
  const sunindextype* p = ic->pivots;
  if (!d || !p || static_cast<size_t>(SM_ROWS_D(A)) != n ||
      static_cast<size_t>(SM_COLUMNS_D(A)) != n)
    return rc;
  fc->inv_diag.resize(n);
  for (size_t k = 0; k < n; ++k) {
    const double inv = 1.0 / d[k * n + k];
    if (!std::isfinite(inv) || !std::isfinite(d[k * n + k])) return rc;
    fc->inv_diag[k] = inv;
  }
  fc->perm_from.clear();
  fc->perm_to.clear();
  for (size_t k = 0; k < n; ++k) {
    const size_t pk = static_cast<size_t>(p[k]);
    if (pk != k) {
      fc->perm_from.push_back(static_cast<uint8_t>(k));
      fc->perm_to.push_back(static_cast<uint8_t>(pk));
    }
  }
  fc->l_off.resize(n);
  fc->l_row.clear();
  fc->l_val.clear();
  for (size_t k = 0; k + 1 < n; ++k) {
    fc->l_off[k] = fc->l_row.size();
    const double* col_k = d + k * n;
    for (size_t i = k + 1; i < n; ++i) {
      const double v = col_k[i];
      if (!std::isfinite(v)) return rc;
      if (v != 0.0) {
        fc->l_row.push_back(static_cast<uint8_t>(i));
        fc->l_val.push_back(v);
      }
    }
  }
  fc->l_off[n - 1] = fc->l_row.size();
  fc->u_off.resize(n);
  fc->u_row.clear();
  fc->u_val.clear();
  for (size_t k = 0; k < n; ++k) {
    fc->u_off[k] = fc->u_row.size();
    const double* col_k = d + k * n;
    for (size_t i = 0; i < k; ++i) {
      const double v = col_k[i];
      if (!std::isfinite(v)) return rc;
      if (v != 0.0) {
        fc->u_row.push_back(static_cast<uint8_t>(i));
        fc->u_val.push_back(v);
      }
    }
  }
  fc->fast_ok = true;
  return rc;
}
inline int fast_dense_solve(SUNLinearSolver S, SUNMatrix A, N_Vector x,
                            N_Vector b, realtype) {
  if (!A || !S || !x || !b) return SUNLS_MEM_NULL;
  auto* fc = static_cast<FastDenseContent*>(S->content);
  auto* ic = static_cast<SUNLinearSolverContent_Dense>(fc->inner->content);
  if (!fc->fast_ok) return fast_dense_solve_contig(ic, A, x, b);
  const size_t n = fc->n;
  const double* __restrict bv = NV_DATA_S(b);
  double* __restrict xv = NV_DATA_S(x);
  if (!bv || !xv) {
    ic->last_flag = SUNLS_MEM_FAIL;
    return SUNLS_MEM_FAIL;
  }
  double buf[64];
  double* __restrict w = (n <= 64) ? buf : xv;
  if (w != bv) std::memcpy(w, bv, n * sizeof(double));
  const size_t n_perm = fc->perm_from.size();
  const uint8_t* __restrict pf = fc->perm_from.data();
  const uint8_t* __restrict pt = fc->perm_to.data();
  for (size_t i = 0; i < n_perm; ++i) std::swap(w[pf[i]], w[pt[i]]);
  const size_t* __restrict l_off = fc->l_off.data();
  const uint8_t* __restrict l_row = fc->l_row.data();
  const double* __restrict l_val = fc->l_val.data();
  for (size_t k = 0; k + 1 < n; ++k) {
    const double bk = w[k];
    if (bk == 0.0) continue;
    const size_t lo = l_off[k], hi = l_off[k + 1];
    for (size_t e = lo; e < hi; ++e) w[l_row[e]] -= l_val[e] * bk;
  }
  const double* __restrict inv_d = fc->inv_diag.data();
  const size_t* __restrict u_off = fc->u_off.data();
  const uint8_t* __restrict u_row = fc->u_row.data();
  const double* __restrict u_val = fc->u_val.data();
  for (size_t k = n - 1; k > 0; --k) {
    const double bk = w[k] * inv_d[k];
    w[k] = bk;
    if (bk == 0.0) continue;
    const size_t lo = u_off[k];
    const size_t hi = (k + 1 < n) ? u_off[k + 1] : fc->u_row.size();
    for (size_t e = lo; e < hi; ++e) w[u_row[e]] -= u_val[e] * bk;
  }
  w[0] *= inv_d[0];
  if (w != xv) std::memcpy(xv, w, n * sizeof(double));
  ic->last_flag = SUNLS_SUCCESS;
  return SUNLS_SUCCESS;
}
inline int fast_dense_free(SUNLinearSolver S) {
  if (!S) return SUNLS_SUCCESS;
  auto* fc = static_cast<FastDenseContent*>(S->content);
  if (fc) {
    if (fc->inner) SUNLinSolFree(fc->inner);
    delete fc;
    S->content = nullptr;
  }
  SUNLinSolFreeEmpty(S);
  return SUNLS_SUCCESS;
}

}  // namespace solver_detail

inline SUNLinearSolver make_fast_dense_linsol(N_Vector y, SUNMatrix A,
                                              SUNContext ctx, sunindextype n) {
  SUNLinearSolver inner = SUNLinSol_Dense(y, A, ctx);
  if (!inner) return nullptr;
  if (n <= 2) {
    use_fixed_dense_linsol(inner, n);
    return inner;
  }
  if (n > 64) return inner;
  SUNLinearSolver wrapper = SUNLinSolNewEmpty(ctx);
  if (!wrapper) return inner;
  auto* fc = new solver_detail::FastDenseContent();
  fc->inner = inner;
  fc->n = static_cast<size_t>(n);
  wrapper->content = fc;
  wrapper->ops->gettype = &solver_detail::fast_dense_gettype;
  wrapper->ops->getid = &solver_detail::fast_dense_getid;
  wrapper->ops->initialize = &solver_detail::fast_dense_initialize;
  wrapper->ops->setup = &solver_detail::fast_dense_setup;
  wrapper->ops->solve = &solver_detail::fast_dense_solve;
  wrapper->ops->lastflag = &solver_detail::fast_dense_lastflag;
  wrapper->ops->space = &solver_detail::fast_dense_space;
  wrapper->ops->free = &solver_detail::fast_dense_free;
  return wrapper;
}

}  // namespace stanli

#endif
