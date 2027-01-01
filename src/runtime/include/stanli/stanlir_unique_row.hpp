// Repeated rows of a data design matrix: a linear predictor computed once
// per distinct row, and a likelihood term evaluated once per distinct row
// from sufficient statistics of its outcomes.
//
// Many regressions have far fewer distinct design rows than observations
// (factor predictors, stratified designs, IRT person covariates). With the
// data bound, pass_unique_rows finds a data matrix X with finite entries
// whose N rows hold only U distinct values (compared bit for bit) and
// rewrites, in function fn:
//
//   1. a likelihood term over X * beta. The term is one of normal_lpdf,
//      bernoulli_logit_lpmf, binomial_logit_lpmf or poisson_log_lpmf of a
//      location built by adding scalars and data vectors to X * beta, or
//      one of normal_id_glm_lpdf, bernoulli_logit_glm_lpmf,
//      binomial_logit_glm_lpmf or poisson_log_glm_lpmf with a scalar or
//      data intercept (and a scalar sigma for the normals). The term becomes
//      a sum over the U distinct rows of the family's log density in its
//      sufficient statistics: the count of rows, the sum of the outcomes and,
//      for binomial, the sum of the trials; for normal the count, the mean,
//      the residual of the mean and the centred sum of squares, all computed
//      in extended precision at preparation. The constants that do not
//      depend on a parameter (the lgamma and lchoose sums and N log(2 pi) / 2)
//      are summed once at preparation and kept or dropped as propto says.
//      The value and gradient then take O(U) work instead of O(N). The
//      rewrite needs U <= N / 4, because the guard and the collapsed term
//      each pass over every distinct row.
//
//      The rewritten term runs only when every distinct predictor is finite
//      or, for normal, when the scale is positive and finite and the sum of
//      squared scaled residuals is below 2^1023. The normal residuals keep
//      the original's order ((y - X * beta) - alpha for the GLM) and are
//      scaled by 1 / sigma before they are squared, as normal_id_glm does.
//      Otherwise the original term runs on all N rows, so
//      each rejection, its message and its index, and every infinite or NaN
//      result, is the original's. Terms
//      whose outcomes are out of the family's support, or not finite, are
//      left alone, as is any term that is elementwise or inside a loop.
//
//   2. a remaining data matrix product X * beta, as X_u * beta gathered back
//      to the N rows (a broadcast when U is 1), when that halves the
//      multiply-adds. The gather's reverse pass adds each row's adjoint into
//      its distinct row in descending row order, the same in every engine.
//      So that this sum cannot overflow where the original's products of
//      entries and adjoints stay finite, the product is formed from beta
//      times a power of two s above the largest group, and the gathered
//      rows are multiplied by 1 / s. Where X_u * (s * beta) is not finite
//      the original product runs in the other arm of an If. Dividing tiny
//      adjoints by s, and rounding X_u^T times them before the gradient is
//      multiplied by s, can move the gradient by subnormal amounts, so the
//      rewrite needs s * max|x| <= 2^52, which bounds the change by
//      N * 2^-1022.
//
// Every engine runs the result: the pass emits only ordinary StanLIR ops
// (a matrix-vector call, elementwise ops, a Reduce, a Gather and an If).
#ifndef STANLI_STANLIR_UNIQUE_ROW_HPP
#define STANLI_STANLIR_UNIQUE_ROW_HPP

#include <stanli/stanlir.hpp>

#include <cstdint>
#include <optional>
#include <vector>

namespace stanli {
namespace ir {

// The rows of a table grouped by bitwise equality of every key column, the
// groups numbered in the order of their first row.
struct RowGroups {
  std::vector<int32_t> group_of;  // per row
  std::vector<int32_t> first;     // per group, its first row
  int64_t count() const { return (int64_t)first.size(); }
};

// Groups the n_rows rows whose key is the value at each column of `cols`
// (each a pointer to n_rows doubles). Two rows share a group only if every
// key value has the same bits, so -0.0 and 0.0 differ. Nothing when there
// are more than max_groups groups.
std::optional<RowGroups> group_rows(const std::vector<const double*>& cols,
                                    int64_t n_rows, int64_t max_groups);

struct UniqueRowStats {
  int terms_collapsed = 0;
  int products_deduplicated = 0;
};

// The rewrite above, on a LogProb function before reverse AD. Returns the
// number of sites rewritten.
int pass_unique_rows(Module& m, uint32_t fn_idx,
                     UniqueRowStats* stats = nullptr);

}  // namespace ir
}  // namespace stanli

#endif
