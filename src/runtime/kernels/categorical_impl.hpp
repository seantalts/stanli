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
    double* out_normalizer, bool propto = false, bool arg_is_autodiff = true) {
  static constexpr const char* kFn = "categorical_logit_lpmf";
  const Eigen::Index n = arg.size();
  if (STANLI_CHECKS_UNLIKELY(outcome < 1 ||
                             static_cast<Eigen::Index>(outcome) > n)) {
    stanli::checks::check_bounded(kFn, "categorical outcome out of support",
                                  outcome, 1, n);
  }
  const double* data = arg.data();
  double max_val = data[0];
  bool all_finite = std::isfinite(max_val);
  bool any_nan = std::isnan(max_val);
  for (Eigen::Index i = 1; i < n; ++i) {
    const double v = data[i];
    all_finite = all_finite & std::isfinite(v);
    any_nan = any_nan | std::isnan(v);
    if (v > max_val) max_val = v;
  }
  if (arg_is_autodiff) {
    if (STANLI_CHECKS_UNLIKELY(!all_finite)) {
      stanli::checks::check_finite(kFn, "log odds parameter", arg);
    }
  } else {
    if (STANLI_CHECKS_UNLIKELY(any_nan)) {
      stanli::checks::check_not_nan(kFn, "log odds parameter", arg);
    }
    constexpr double kNegInf = -std::numeric_limits<double>::infinity();
    constexpr double kPosInf = std::numeric_limits<double>::infinity();
    if (STANLI_CHECKS_UNLIKELY(!(max_val > kNegInf))) {
      stanli::checks::check_greater(kFn, "log odds parameter", max_val,
                                    kNegInf);
    }
    if (propto) return 0.0;
    if (STANLI_CHECKS_UNLIKELY(max_val == kPosInf)) {
      int num_inf = 0;
      for (Eigen::Index i = 0; i < n; ++i)
        if (data[i] == kPosInf) ++num_inf;
      if (data[outcome - 1] != kPosInf) return kNegInf;
      return -std::log(static_cast<double>(num_inf));
    }
  }
  if (propto) return 0.0;
  const double normalizer =
      n == 1 ? max_val
             : max_val + std::log((arg.array() - max_val).exp().sum());
  if (out_normalizer != nullptr) *out_normalizer = normalizer;
  return data[outcome - 1] - normalizer;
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
