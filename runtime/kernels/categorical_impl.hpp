#ifndef STANLI_CATEGORICAL_IMPL_HPP
#define STANLI_CATEGORICAL_IMPL_HPP

#include <stanli/math_checks.hpp>

#include <Eigen/Core>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace stanli {
namespace cat_detail {

inline int categorical_outcome(double value) {
  if (!std::isfinite(value) || std::trunc(value) != value ||
      value < std::numeric_limits<int>::min() ||
      value > std::numeric_limits<int>::max())
    throw std::logic_error("malformed integer categorical outcome");
  return static_cast<int>(value);
}

inline double log_sum_exp_vec(const Eigen::Map<const Eigen::VectorXd>& x) {
  if (x.size() == 0) return -std::numeric_limits<double>::infinity();
  const double max_val = x.maxCoeff();
  if (!std::isfinite(max_val)) return max_val;
  return max_val + std::log((x.array() - max_val).exp().sum());
}

inline double categorical_logit_row_value(
    int outcome, const Eigen::Map<const Eigen::VectorXd>& arg,
    double* out_normalizer, bool propto = false) {
  static constexpr const char* kFn = "categorical_logit_lpmf";
  stanli::checks::check_bounded(kFn, "categorical outcome out of support",
                                outcome, 1, arg.size());
  stanli::checks::check_finite(kFn, "log odds parameter", arg);
  if (propto) return 0.0;
  const double normalizer = log_sum_exp_vec(arg);
  if (out_normalizer != nullptr) *out_normalizer = normalizer;
  return arg.coeff(outcome - 1) - normalizer;
}

// Mirrors categorical_logit_lpmf's subtraction followed by the scalar AoS-var
// log_sum_exp callback (rev/fun/log_sum_exp.hpp): update the selected logit
// first and form the negative seed with -= from zero. Packet exp changes low
// bits and must not replace std::exp.
inline void categorical_logit_row_adjoint(int outcome, int64_t width,
                                          const double* arg, int64_t stride,
                                          double normalizer, double* adj,
                                          double out_adj) {
  adj[static_cast<int64_t>(outcome - 1) * stride] += out_adj;
  double normalizer_adj = 0.0;
  normalizer_adj -= out_adj;
  if (stride == 1) {
    for (int64_t i = 0; i < width; ++i)
      adj[i] += normalizer_adj * std::exp(arg[i] - normalizer);
  } else {
    for (int64_t i = 0; i < width; ++i)
      adj[i * stride] +=
          normalizer_adj * std::exp(arg[i * stride] - normalizer);
  }
}

}  // namespace cat_detail
}  // namespace stanli

#endif  // STANLI_CATEGORICAL_IMPL_HPP
