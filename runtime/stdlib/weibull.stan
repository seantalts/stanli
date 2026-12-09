// weibull_lpdf(y | alpha, sigma): the sum over elements of the terms below.
// Read by tools/stdlib_emit/gen_stdlib.py, which emits gen/weibull.inc.
//
// @family weibull_lpdf OP_WEIBULL_LPDF
// @args y alpha sigma
// @check y finite "Random variable"
// @check alpha positive_finite "Shape parameter"
// @check sigma positive_finite "Scale parameter"
// @support y nonnegative
//
// Each function is one term of one element. A term takes the arguments it
// depends on, by name; with propto it is dropped when none of them is
// autodiff (Stan Math's include_summand).
functions {
  real weibull_t1(real alpha) {
    return log(alpha);
  }
  real weibull_t2(real y, real alpha) {
    return (alpha - 1) * log(y);
  }
  real weibull_t3(real alpha, real sigma) {
    return -alpha * log(sigma);
  }
  real weibull_t4(real y, real alpha, real sigma) {
    // (y / sigma)^alpha from the logs that the other terms take, so that
    // an element takes three logs and one exp, and the pullback none more.
    return -exp(alpha * (log(y) - log(sigma)));
  }
}
