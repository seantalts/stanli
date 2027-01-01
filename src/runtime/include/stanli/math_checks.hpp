// Lightweight pure-C++ replacements for Stan Math's prim/err checks so
// runtime translation units do not pull the ~80-header prim/err + prim/meta
// include closure while preserving exception types and message formatting.
#ifndef STANLI_MATH_CHECKS_HPP
#define STANLI_MATH_CHECKS_HPP

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_CHECKS_COLD_NOINLINE __attribute__((noinline, cold))
#define STANLI_CHECKS_UNLIKELY(x) __builtin_expect(!!(x), 0)
#elif defined(_MSC_VER)
#define STANLI_CHECKS_COLD_NOINLINE __declspec(noinline)
#define STANLI_CHECKS_UNLIKELY(x) (x)
#else
#define STANLI_CHECKS_COLD_NOINLINE
#define STANLI_CHECKS_UNLIKELY(x) (x)
#endif

namespace stanli::checks {

inline constexpr int kErrorIndex = 1;
#ifdef STAN_MATH_CONSTRAINT_TOLERANCE
inline constexpr double kConstraintTolerance = STAN_MATH_CONSTRAINT_TOLERANCE;
#else
inline constexpr double kConstraintTolerance = 1e-8;
#endif

namespace detail {

template <typename T>
struct is_std_vector : std::false_type {};
template <typename T, typename A>
struct is_std_vector<std::vector<T, A>> : std::true_type {};
template <typename T>
inline constexpr bool is_std_vector_v = is_std_vector<std::decay_t<T>>::value;

template <typename T>
inline constexpr bool is_eigen_v =
    std::is_base_of_v<Eigen::EigenBase<std::decay_t<T>>, std::decay_t<T>>;

template <typename T, bool = is_eigen_v<T>>
struct is_eigen_matrix : std::false_type {};
template <typename T>
struct is_eigen_matrix<T, true>
    : std::bool_constant<!std::decay_t<T>::IsVectorAtCompileTime> {};
template <typename T>
inline constexpr bool is_eigen_matrix_v = is_eigen_matrix<T>::value;

template <typename T>
inline constexpr bool is_container_v = is_std_vector_v<T> || is_eigen_v<T>;

template <typename T>
inline constexpr bool is_scalar_v = !is_container_v<T>;

template <typename T>
inline double scalar_val(const T& x) {
  if constexpr (std::is_arithmetic_v<std::decay_t<T>>)
    return static_cast<double>(x);
  else
    return static_cast<double>(value_of_rec(x));
}

template <typename T>
inline size_t seq_size(const T& x) {
  if constexpr (is_container_v<T>)
    return static_cast<size_t>(x.size());
  else
    return 1;
}

template <typename T>
inline decltype(auto) seq_get(const T& x, size_t i) {
  if constexpr (is_std_vector_v<T>)
    return x[i];
  else if constexpr (is_eigen_v<T>)
    return x.coeff(static_cast<Eigen::Index>(i));
  else {
    (void)i;
    return x;
  }
}

template <typename T>
inline size_t max_seq_size(const T& a) {
  return seq_size(a);
}
template <typename T, typename U, typename... Rest>
inline size_t max_seq_size(const T& a, const U& b, const Rest&... rest) {
  const size_t sa = seq_size(a);
  const size_t sr = max_seq_size(b, rest...);
  return sa > sr ? sa : sr;
}

inline void pipe_in(std::stringstream&) {}
template <typename Arg0, typename... Args>
inline void pipe_in(std::stringstream& ss, const Arg0& arg0,
                    const Args&... args) {
  ss << arg0;
  pipe_in(ss, args...);
}

template <typename Exc, typename... Args>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_msg(
    const Args&... args) {
  std::stringstream ss;
  pipe_in(ss, args...);
  throw Exc(ss.str());
}

template <typename... Args>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void
elementwise_throw_domain_error(const Args&... args) {
  throw_msg<std::domain_error>(args...);
}

inline std::string make_iter_name(const char* name) {
  return std::string(name);
}
template <typename First, typename... Rest>
inline std::string make_iter_name(const char* name, First first, Rest... rest) {
  std::ostringstream oss;
  oss << name << '[' << (kErrorIndex + first);
  ((oss << ", " << (kErrorIndex + rest)), ...);
  oss << ']';
  return oss.str();
}

}  // namespace detail

template <typename T>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_domain_error(
    const char* function, const char* name, const T& y, const char* msg1,
    const char* msg2) {
  std::ostringstream message;
  const T* y_ptr = &y;
  message << function << ": " << name << " " << msg1 << (*y_ptr) << msg2;
  throw std::domain_error(message.str());
}

template <typename T>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_domain_error(
    const char* function, const char* name, const T& y, const char* msg1) {
  throw_domain_error(function, name, y, msg1, "");
}

template <typename T>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void invalid_argument(
    const char* function, const char* name, const T& y, const char* msg1,
    const char* msg2) {
  std::ostringstream message;
  message << function << ": " << name << " " << msg1 << y << msg2;
  throw std::invalid_argument(message.str());
}

template <typename T>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void invalid_argument(
    const char* function, const char* name, const T& y, const char* msg1) {
  invalid_argument(function, name, y, msg1, "");
}

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void out_of_range(
    const char* function, int max, int index, const char* msg1 = "",
    const char* msg2 = "") {
  std::ostringstream message;
  message << function << ": accessing element out of range. index " << index
          << " out of range; ";
  if (max == 0) {
    message << "container is empty and cannot be indexed" << msg1 << msg2;
  } else {
    message << "expecting index to be between " << kErrorIndex << " and "
            << (kErrorIndex - 1 + max) << msg1 << msg2;
  }
  throw std::out_of_range(message.str());
}

template <typename T>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_domain_error_vec(
    const char* function, const char* name, const T& y, size_t i,
    const char* msg1, const char* msg2 = "") {
  std::ostringstream vec_name;
  vec_name << name << "[" << (i + kErrorIndex) << "]";
  const std::string vec_name_str = vec_name.str();
  throw_domain_error(function, vec_name_str.c_str(), detail::seq_get(y, i),
                     msg1, msg2);
}

namespace detail {

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_positive_size(
    const char* function, const char* name, const char* expr, int size) {
  throw_msg<std::invalid_argument>(function, ": ", name,
                                   " must have a positive size, but is ", size,
                                   "; dimension size expression = ", expr);
}

template <typename T_size1, typename T_size2>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_size_match(
    const char* function, const char* name_i, T_size1 i, const char* name_j,
    T_size2 j) {
  throw_msg<std::invalid_argument>(function, ": ", name_i, " (", i, ") and ",
                                   name_j, " (", j, ") must match in size");
}

template <typename T_size1, typename T_size2>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_size_match_expr(
    const char* function, const char* expr_i, const char* name_i, T_size1 i,
    const char* expr_j, const char* name_j, T_size2 j) {
  throw_msg<std::invalid_argument>(function, ": ", expr_i, name_i, " (", i,
                                   ") and ", expr_j, name_j, " (", j,
                                   ") must match in size");
}

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_consistent_size(
    const char* function, const char* name, size_t actual, size_t expected) {
  throw_msg<std::invalid_argument>(
      function, ": ", name, " has dimension = ", actual,
      ", expecting dimension = ", expected,
      "; a function was called with arguments of different scalar, "
      "array, vector, or matrix types, and they were not consistently "
      "sized;  all arguments must be scalars or multidimensional values "
      "of the same shape.");
}

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_consistent_sizes(
    const char* function, const char* name1, size_t size_x1, const char* name2,
    size_t size_x2) {
  throw_msg<std::invalid_argument>(
      function, ": ", name1, " has size = ", size_x1, ", but ", name2,
      " has size ", size_x2, "; and they must be the same size.");
}

template <typename T_y, typename T_lo, typename T_hi>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_bounded_vec(
    const char* function, const char* name, const T_y& y, size_t n,
    const T_lo& lo, const T_hi& hi) {
  throw_msg<std::domain_error>(
      function, ": ", name, "[", n + kErrorIndex, "] is ", seq_get(y, n),
      ", but must be in the interval [", lo, ", ", hi, "]");
}

template <typename T_y, typename T_lo, typename T_hi>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_bounded_scalar(
    const char* function, const char* name, const T_y& y, const T_lo& lo,
    const T_hi& hi) {
  throw_msg<std::domain_error>(function, ": ", name, " is ", y,
                               ", but must be in the interval [", lo, ", ", hi,
                               "]");
}

template <typename T_yv, typename T_bv, typename... Ixs>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_bound_cmp(
    const char* cmp_msg, const char* function, const char* name, const T_yv& yv,
    const T_bv& bv, Ixs... ixs) {
  throw_domain_error(
      function, make_iter_name(name, ixs...).c_str(), yv, "is ",
      (std::string(cmp_msg) + std::to_string(scalar_val(bv))).c_str());
}

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_range_nested(
    const char* function, int max, int index, int nested_level,
    const char* error_msg) {
  std::stringstream msg;
  msg << "; index position = " << nested_level;
  out_of_range(function, max, index, msg.str().c_str(), error_msg);
}

template <typename T_v>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_lower_triangular(
    const char* function, const char* name, Eigen::Index m, Eigen::Index n,
    const T_v& v) {
  throw_msg<std::domain_error>(function, ": ", name,
                               " is not lower triangular; ", name, "[",
                               kErrorIndex + m, ",", kErrorIndex + n, "]=", v);
}

template <typename T_v1, typename T_v2>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_symmetric(
    const char* function, const char* name, Eigen::Index m, Eigen::Index n,
    const T_v1& v1, const T_v2& v2) {
  throw_msg<std::domain_error>(function, ": ", name, " is not symmetric. ",
                               name, "[", kErrorIndex + m, ",", kErrorIndex + n,
                               "] = ", v1, ", but ", name, "[", kErrorIndex + n,
                               ",", kErrorIndex + m, "] = ", v2);
}

template <typename T_v>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_order_violation(
    const char* kind, const char* cmp, const char* function, const char* name,
    size_t n, const T_v& cur, const T_v& prev) {
  throw_msg<std::domain_error>(function, ": ", name, " is not a valid ", kind,
                               " vector. The element at ", kErrorIndex + n,
                               " is ", cur, ", but should be ", cmp,
                               " the previous element, ", prev);
}

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_positive_ordered(
    const char* function, const char* name, double y0) {
  throw_msg<std::domain_error>(function, ": ", name,
                               " is not a valid positive_ordered vector. The "
                               "element at ",
                               kErrorIndex, " is ", y0,
                               ", but should be positive.");
}

template <typename... LabelArgs>
[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_sum_check(
    const char* function, const char* name, const char* desc, double sum,
    double target, const LabelArgs&... label) {
  std::stringstream msg;
  msg << function << ": " << name << " " << desc;
  msg.precision(10);
  msg << " sum(" << name;
  pipe_in(msg, label...);
  msg << ") = " << sum << ", but should be ";
  msg.precision(6);
  msg << target;
  throw std::domain_error(msg.str());
}

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_simplex_neg(
    const char* function, const char* name, Eigen::Index n, double v) {
  throw_msg<std::domain_error>(
      function, ": ", name, " is not a valid simplex. ", name, "[",
      n + kErrorIndex, "] = ", v, ", but should be greater than or equal to 0");
}

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_stochastic_neg(
    const char* kind, const char* function, const char* name, Eigen::Index i,
    double v) {
  // Matches Stan Math's check_stochastic_{column,row} message verbatim.
  throw_msg<std::domain_error>(
      function, ": ", name, " is not a valid ", kind, " stochastic matrix. ",
      name, "[", i + kErrorIndex, ", ", i + kErrorIndex, "] = ", v,
      ", but should be greater than or equal to 0");
}

[[noreturn]] STANLI_CHECKS_COLD_NOINLINE inline void throw_corr_matrix_diag(
    const char* function, const char* name, Eigen::Index k, double d) {
  throw_msg<std::domain_error>(function, ": ", name,
                               " is not a valid correlation matrix. ", name,
                               "(", kErrorIndex + k, ",", kErrorIndex + k,
                               ") is ", d, ", but should be near 1.0");
}

}  // namespace detail

template <typename F, typename T, typename... Indexings>
inline void elementwise_check(const F& is_good, const char* function,
                              const char* name, const T& x, const char* must_be,
                              const Indexings&... indexings) {
  using Dec = std::decay_t<T>;
  if constexpr (detail::is_scalar_v<Dec>) {
    if (STANLI_CHECKS_UNLIKELY(!is_good(detail::scalar_val(x)))) {
      detail::elementwise_throw_domain_error(function, ": ", name, indexings...,
                                             " is ", x, ", but must be ",
                                             must_be, "!");
    }
  } else if constexpr (detail::is_std_vector_v<Dec>) {
    for (size_t j = 0; j < x.size(); ++j) {
      elementwise_check(is_good, function, name, x[j], must_be, indexings...,
                        "[", j + kErrorIndex, "]");
    }
  } else {
    const auto& d = x.derived();
    constexpr bool kLinear =
        (Eigen::internal::traits<Dec>::Flags & Eigen::LinearAccessBit) ||
        Dec::IsVectorAtCompileTime;
    constexpr bool kRowMajor =
        (Eigen::internal::traits<Dec>::Flags & Eigen::RowMajorBit) != 0;
    if constexpr (kLinear) {
      for (Eigen::Index i = 0; i < d.size(); ++i) {
        const double scal = detail::scalar_val(d.coeff(i));
        if (STANLI_CHECKS_UNLIKELY(!is_good(scal))) {
          if constexpr (Dec::IsVectorAtCompileTime) {
            detail::elementwise_throw_domain_error(
                function, ": ", name, indexings..., "[", i + kErrorIndex,
                "] is ", scal, ", but must be ", must_be, "!");
          } else if constexpr (kRowMajor) {
            detail::elementwise_throw_domain_error(
                function, ": ", name, indexings..., "[",
                i / d.cols() + kErrorIndex, ", ", i % d.cols() + kErrorIndex,
                "] is ", scal, ", but must be ", must_be, "!");
          } else {
            detail::elementwise_throw_domain_error(
                function, ": ", name, indexings..., "[",
                i % d.rows() + kErrorIndex, ", ", i / d.rows() + kErrorIndex,
                "] is ", scal, ", but must be ", must_be, "!");
          }
        }
      }
    } else if constexpr (!kRowMajor) {
      for (Eigen::Index i = 0; i < d.rows(); ++i) {
        for (Eigen::Index j = 0; j < d.cols(); ++j) {
          const double scal = detail::scalar_val(d.coeff(i, j));
          if (STANLI_CHECKS_UNLIKELY(!is_good(scal))) {
            detail::elementwise_throw_domain_error(
                function, ": ", name, indexings..., "[", i + kErrorIndex, ", ",
                j + kErrorIndex, "] is ", scal, ", but must be ", must_be, "!");
          }
        }
      }
    } else {
      for (Eigen::Index j = 0; j < d.cols(); ++j) {
        for (Eigen::Index i = 0; i < d.rows(); ++i) {
          const double scal = detail::scalar_val(d.coeff(i, j));
          if (STANLI_CHECKS_UNLIKELY(!is_good(scal))) {
            detail::elementwise_throw_domain_error(
                function, ": ", name, indexings..., "[", i + kErrorIndex, ", ",
                j + kErrorIndex, "] is ", scal, ", but must be ", must_be, "!");
          }
        }
      }
    }
  }
}

template <typename T>
inline void check_finite(const char* function, const char* name, const T& y) {
  elementwise_check([](double x) { return std::isfinite(x); }, function, name,
                    y, "finite");
}

template <typename T>
inline void check_not_nan(const char* function, const char* name, const T& y) {
  elementwise_check([](double x) { return !std::isnan(x); }, function, name, y,
                    "not nan");
}

template <typename T>
inline void check_positive(const char* function, const char* name, const T& y) {
  elementwise_check([](double x) { return x > 0.0; }, function, name, y,
                    "positive");
}

inline void check_positive(const char* function, const char* name,
                           const char* expr, int size) {
  if (STANLI_CHECKS_UNLIKELY(size <= 0)) {
    detail::throw_positive_size(function, name, expr, size);
  }
}

template <typename T>
inline void check_positive_finite(const char* function, const char* name,
                                  const T& y) {
  elementwise_check([](double x) { return x > 0.0 && std::isfinite(x); },
                    function, name, y, "positive finite");
}

template <typename T>
inline void check_nonnegative(const char* function, const char* name,
                              const T& y) {
  elementwise_check([](double x) { return x >= 0.0; }, function, name, y,
                    "nonnegative");
}

template <typename T_size1, typename T_size2>
inline void check_size_match(const char* function, const char* name_i,
                             T_size1 i, const char* name_j, T_size2 j) {
  if (STANLI_CHECKS_UNLIKELY(i != static_cast<T_size1>(j))) {
    detail::throw_size_match(function, name_i, i, name_j, j);
  }
}

template <typename T_size1, typename T_size2>
inline void check_size_match(const char* function, const char* expr_i,
                             const char* name_i, T_size1 i, const char* expr_j,
                             const char* name_j, T_size2 j) {
  if (STANLI_CHECKS_UNLIKELY(i != static_cast<T_size1>(j))) {
    detail::throw_size_match_expr(function, expr_i, name_i, i, expr_j, name_j,
                                  j);
  }
}

template <typename T>
inline void check_nonzero_size(const char* function, const char* name,
                               const T& y) {
  if (STANLI_CHECKS_UNLIKELY(y.size() == 0)) {
    invalid_argument(function, name, 0, "has size ",
                     ", but must have a non-zero size");
  }
}

template <typename T>
inline void check_square(const char* function, const char* name, const T& y) {
  check_size_match(function, "Expecting a square matrix; rows of ", name,
                   y.rows(), "columns of ", name, y.cols());
}

template <typename T1, typename T2>
inline void check_matching_sizes(const char* function, const char* name1,
                                 const T1& y1, const char* name2,
                                 const T2& y2) {
  check_size_match(function, "size of ", name1, y1.size(), "size of ", name2,
                   y2.size());
}

template <typename T1, typename T2>
inline void check_multiplicable(const char* function, const char* name1,
                                const T1& y1, const char* name2, const T2& y2) {
  check_size_match(function, "Columns of ", name1, y1.cols(), "Rows of ", name2,
                   y2.rows());
}

template <typename T>
inline void check_consistent_size(const char* function, const char* name,
                                  const T& x, size_t expected_size) {
  if constexpr (detail::is_container_v<T>) {
    if (STANLI_CHECKS_UNLIKELY(expected_size != detail::seq_size(x))) {
      detail::throw_consistent_size(function, name, detail::seq_size(x),
                                    expected_size);
    }
  } else {
    (void)function;
    (void)name;
    (void)x;
    (void)expected_size;
  }
}

inline void check_consistent_sizes(const char*) {}
template <typename T1>
inline void check_consistent_sizes(const char*, const char*, const T1&) {}
template <typename T1, typename T2, typename... Ts>
inline void check_consistent_sizes(const char* function, const char* name1,
                                   const T1& x1, const char* name2,
                                   const T2& x2, const Ts&... names_and_xs) {
  if constexpr (!detail::is_container_v<T1> && detail::is_container_v<T2>) {
    check_consistent_sizes(function, name2, x2, name1, x1, names_and_xs...);
  } else if constexpr (!detail::is_container_v<T2>) {
    check_consistent_sizes(function, name1, x1, names_and_xs...);
  } else if (detail::seq_size(x1) == detail::seq_size(x2)) {
    check_consistent_sizes(function, name1, x1, names_and_xs...);
  } else {
    detail::throw_consistent_sizes(function, name1, detail::seq_size(x1), name2,
                                   detail::seq_size(x2));
  }
}

template <typename T_y, typename T_low, typename T_high>
inline void check_bounded(const char* function, const char* name, const T_y& y,
                          const T_low& low, const T_high& high) {
  if (STANLI_CHECKS_UNLIKELY(detail::seq_size(y) == 0 ||
                             detail::seq_size(low) == 0 ||
                             detail::seq_size(high) == 0)) {
    return;
  }
  if constexpr (detail::is_container_v<T_y>) {
    const size_t n_y = detail::seq_size(y);
    const size_t n_lo = detail::seq_size(low);
    const size_t n_hi = detail::seq_size(high);
    for (size_t n = 0; n < n_y; ++n) {
      const auto lo = detail::seq_get(low, n_lo == 1 ? 0 : n);
      const auto hi = detail::seq_get(high, n_hi == 1 ? 0 : n);
      const auto yv = detail::seq_get(y, n);
      if (STANLI_CHECKS_UNLIKELY(!(lo <= yv && yv <= hi))) {
        detail::throw_bounded_vec(function, name, y, n, lo, hi);
      }
    }
  } else {
    const size_t n_lo = detail::seq_size(low);
    const size_t n_hi = detail::seq_size(high);
    const size_t n_max = detail::max_seq_size(low, high);
    for (size_t n = 0; n < n_max; ++n) {
      const auto lo = detail::seq_get(low, n_lo == 1 ? 0 : n);
      const auto hi = detail::seq_get(high, n_hi == 1 ? 0 : n);
      if (STANLI_CHECKS_UNLIKELY(!(lo <= y && y <= hi))) {
        detail::throw_bounded_scalar(function, name, y, lo, hi);
      }
    }
  }
}

template <typename Pred, typename T_y, typename T_b, typename... Idxs>
inline void check_bound_cmp(Pred pred, const char* cmp_msg,
                            const char* function, const char* name,
                            const T_y& y, const T_b& bound, Idxs... idxs) {
  constexpr bool kYMat = detail::is_eigen_matrix_v<T_y>;
  constexpr bool kBMat = detail::is_eigen_matrix_v<T_b>;
  if constexpr (detail::is_scalar_v<T_y> && detail::is_scalar_v<T_b>) {
    if (STANLI_CHECKS_UNLIKELY(!pred(y, bound)))
      detail::throw_bound_cmp(cmp_msg, function, name, y, bound, idxs...);
  } else if constexpr (detail::is_scalar_v<T_y> && kBMat) {
    for (Eigen::Index j = 0; j < bound.cols(); ++j) {
      for (Eigen::Index i = 0; i < bound.rows(); ++i) {
        const auto bv = bound.coeff(i, j);
        if (STANLI_CHECKS_UNLIKELY(!pred(y, bv)))
          detail::throw_bound_cmp(cmp_msg, function, name, y, bv, idxs...);
      }
    }
  } else if constexpr (detail::is_scalar_v<T_y> &&
                       detail::is_container_v<T_b>) {
    const size_t n = detail::seq_size(bound);
    for (size_t i = 0; i < n; ++i) {
      const auto bv = detail::seq_get(bound, i);
      if (STANLI_CHECKS_UNLIKELY(!pred(y, bv)))
        detail::throw_bound_cmp(cmp_msg, function, name, y, bv, idxs...);
    }
  } else if constexpr (kYMat && detail::is_scalar_v<T_b>) {
    for (Eigen::Index j = 0; j < y.cols(); ++j) {
      for (Eigen::Index i = 0; i < y.rows(); ++i) {
        const auto yv = y.coeff(i, j);
        if (STANLI_CHECKS_UNLIKELY(!pred(yv, bound)))
          detail::throw_bound_cmp(cmp_msg, function, name, yv, bound, i, j,
                                  idxs...);
      }
    }
  } else if constexpr (detail::is_container_v<T_y> &&
                       detail::is_scalar_v<T_b>) {
    const size_t n = detail::seq_size(y);
    for (size_t i = 0; i < n; ++i) {
      const auto yv = detail::seq_get(y, i);
      if (STANLI_CHECKS_UNLIKELY(!pred(yv, bound)))
        detail::throw_bound_cmp(cmp_msg, function, name, yv, bound, i, idxs...);
    }
  } else if constexpr (kYMat && kBMat) {
    for (Eigen::Index j = 0; j < y.cols(); ++j) {
      for (Eigen::Index i = 0; i < y.rows(); ++i) {
        const auto yv = y.coeff(i, j);
        const auto bv = bound.coeff(i, j);
        if (STANLI_CHECKS_UNLIKELY(!pred(yv, bv)))
          detail::throw_bound_cmp(cmp_msg, function, name, yv, bv, i, j,
                                  idxs...);
      }
    }
  } else {
    const size_t n = detail::seq_size(y);
    for (size_t i = 0; i < n; ++i) {
      const auto yv = detail::seq_get(y, i);
      const auto bv = detail::seq_get(bound, i);
      if (STANLI_CHECKS_UNLIKELY(!pred(yv, bv)))
        detail::throw_bound_cmp(cmp_msg, function, name, yv, bv, i, idxs...);
    }
  }
}

template <typename T_y, typename T_high, typename... Idxs>
inline void check_less(const char* function, const char* name, const T_y& y,
                       const T_high& high, Idxs... idxs) {
  check_bound_cmp([](const auto& a, const auto& b) { return a < b; },
                  ", but must be less than ", function, name, y, high, idxs...);
}

template <typename T_y, typename T_high, typename... Idxs>
inline void check_less_or_equal(const char* function, const char* name,
                                const T_y& y, const T_high& high,
                                Idxs... idxs) {
  check_bound_cmp([](const auto& a, const auto& b) { return a <= b; },
                  ", but must be less than or equal to ", function, name, y,
                  high, idxs...);
}

template <typename T_y, typename T_low, typename... Idxs>
inline void check_greater(const char* function, const char* name, const T_y& y,
                          const T_low& low, Idxs... idxs) {
  check_bound_cmp([](const auto& a, const auto& b) { return a > b; },
                  ", but must be greater than ", function, name, y, low,
                  idxs...);
}

template <typename T_y, typename T_low, typename... Idxs>
inline void check_greater_or_equal(const char* function, const char* name,
                                   const T_y& y, const T_low& low,
                                   Idxs... idxs) {
  check_bound_cmp([](const auto& a, const auto& b) { return a >= b; },
                  ", but must be greater than or equal to ", function, name, y,
                  low, idxs...);
}

inline void check_range(const char* function, const char*, int max, int index,
                        int nested_level, const char* error_msg) {
  if (STANLI_CHECKS_UNLIKELY(
          !(index >= kErrorIndex && index < max + kErrorIndex))) {
    detail::throw_range_nested(function, max, index, nested_level, error_msg);
  }
}

inline void check_range(const char* function, const char*, int max, int index,
                        const char* error_msg) {
  if (STANLI_CHECKS_UNLIKELY(
          !(index >= kErrorIndex && index < max + kErrorIndex))) {
    out_of_range(function, max, index, error_msg);
  }
}

inline void check_range(const char* function, const char*, int max, int index) {
  if (STANLI_CHECKS_UNLIKELY(
          !(index >= kErrorIndex && index < max + kErrorIndex))) {
    out_of_range(function, max, index);
  }
}

template <typename T>
inline void check_lower_triangular(const char* function, const char* name,
                                   const T& y) {
  for (Eigen::Index n = 1; n < y.cols(); ++n) {
    for (Eigen::Index m = 0; m < n && m < y.rows(); ++m) {
      if (STANLI_CHECKS_UNLIKELY(y(m, n) != 0)) {
        detail::throw_lower_triangular(function, name, m, n, y(m, n));
      }
    }
  }
}

template <typename T>
inline void check_symmetric(const char* function, const char* name,
                            const T& y) {
  check_square(function, name, y);
  const Eigen::Index k = y.rows();
  if (k <= 1) return;
  for (Eigen::Index m = 0; m < k; ++m) {
    for (Eigen::Index n = m + 1; n < k; ++n) {
      const double a = detail::scalar_val(y(m, n));
      const double b = detail::scalar_val(y(n, m));
      if (STANLI_CHECKS_UNLIKELY(!(std::fabs(a - b) <= kConstraintTolerance))) {
        detail::throw_symmetric(function, name, m, n, y(m, n), y(n, m));
      }
    }
  }
}

template <typename T>
inline void check_sorted(const char* function, const char* name, const T& y) {
  const size_t len = detail::seq_size(y);
  for (size_t n = 1; n < len; ++n) {
    const auto cur = detail::seq_get(y, n);
    const auto prev = detail::seq_get(y, n - 1);
    if (STANLI_CHECKS_UNLIKELY(!(cur >= prev))) {
      detail::throw_order_violation("sorted", "greater than or equal to",
                                    function, name, n, cur, prev);
    }
  }
}

template <typename T>
inline void check_ordered(const char* function, const char* name, const T& y) {
  if constexpr (detail::is_std_vector_v<T> &&
                !std::is_arithmetic_v<typename T::value_type>) {
    for (size_t i = 0; i < y.size(); ++i) {
      check_ordered(function, detail::make_iter_name(name, i).c_str(), y[i]);
    }
  } else {
    const size_t len = detail::seq_size(y);
    for (size_t n = 1; n < len; ++n) {
      const auto cur = detail::seq_get(y, n);
      const auto prev = detail::seq_get(y, n - 1);
      if (STANLI_CHECKS_UNLIKELY(!(cur > prev))) {
        detail::throw_order_violation("ordered", "greater than", function, name,
                                      n, cur, prev);
      }
    }
  }
}

template <typename T>
inline void check_positive_ordered(const char* function, const char* name,
                                   const T& y) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (size_t i = 0; i < y.size(); ++i) {
      check_positive_ordered(function, detail::make_iter_name(name, i).c_str(),
                             y[i]);
    }
  } else {
    if (y.size() == 0) return;
    const auto y0 = detail::scalar_val(y.coeff(0));
    if (STANLI_CHECKS_UNLIKELY(!(y0 > 0.0))) {
      detail::throw_positive_ordered(function, name, y0);
    }
    check_ordered(function, name, y);
  }
}

template <typename T>
inline void check_simplex(const char* function, const char* name,
                          const T& theta) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (size_t i = 0; i < theta.size(); ++i) {
      check_simplex(function, detail::make_iter_name(name, i).c_str(),
                    theta[i]);
    }
  } else {
    check_nonzero_size(function, name, theta);
    const double sum = static_cast<double>(theta.sum());
    if (STANLI_CHECKS_UNLIKELY(
            !(std::fabs(1.0 - sum) <= kConstraintTolerance))) {
      detail::throw_sum_check(function, name, "is not a valid simplex.", sum,
                              1.0);
    }
    for (Eigen::Index n = 0; n < theta.size(); ++n) {
      const double v = detail::scalar_val(theta.coeff(n));
      if (STANLI_CHECKS_UNLIKELY(!(v >= 0.0))) {
        detail::throw_simplex_neg(function, name, n, v);
      }
    }
  }
}

template <typename T>
inline void check_unit_vector(const char* function, const char* name,
                              const T& theta) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (size_t i = 0; i < theta.size(); ++i) {
      check_unit_vector(function, detail::make_iter_name(name, i).c_str(),
                        theta[i]);
    }
  } else {
    check_nonzero_size(function, name, theta);
    const double ssq = static_cast<double>(theta.squaredNorm());
    if (STANLI_CHECKS_UNLIKELY(
            !(std::fabs(1.0 - ssq) <= kConstraintTolerance))) {
      throw_domain_error(
          function, name, ssq,
          "is not a valid unit vector. The sum of the squares of the elements "
          "should be 1, but is ");
    }
  }
}

template <typename T>
inline void check_sum_to_zero(const char* function, const char* name,
                              const T& theta) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (size_t i = 0; i < theta.size(); ++i) {
      check_sum_to_zero(function, detail::make_iter_name(name, i).c_str(),
                        theta[i]);
    }
  } else {
    check_nonzero_size(function, name, theta);
    const double sum = static_cast<double>(theta.sum());
    if (STANLI_CHECKS_UNLIKELY(!(std::fabs(sum) <= kConstraintTolerance))) {
      detail::throw_sum_check(function, name, "does not sum to zero.", sum,
                              0.0);
    }
  }
}

template <bool Column, typename T>
inline void check_stochastic_impl(const char* function, const char* name,
                                  const T& theta) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (size_t i = 0; i < theta.size(); ++i) {
      check_stochastic_impl<Column>(
          function, detail::make_iter_name(name, i).c_str(), theta[i]);
    }
  } else {
    check_nonzero_size(function, name, theta);
    constexpr const char* kKind = Column ? "column" : "row";
    constexpr const char* kDesc =
        Column ? "is not a valid column stochastic matrix."
               : "is not a valid row stochastic matrix.";
    const Eigen::Index outer = Column ? theta.cols() : theta.rows();
    const Eigen::Index inner = Column ? theta.rows() : theta.cols();
    for (Eigen::Index o = 0; o < outer; ++o) {
      double vec_sum = 0.0;
      for (Eigen::Index k = 0; k < inner; ++k) {
        const Eigen::Index r = Column ? k : o;
        const Eigen::Index c = Column ? o : k;
        const double v = detail::scalar_val(theta.coeff(r, c));
        if (STANLI_CHECKS_UNLIKELY(!(v >= 0.0))) {
          detail::throw_stochastic_neg(kKind, function, name, r, v);
        }
        vec_sum += v;
      }
      if (STANLI_CHECKS_UNLIKELY(
              !(std::fabs(1.0 - vec_sum) <= kConstraintTolerance))) {
        if constexpr (Column)
          detail::throw_sum_check(function, name, kDesc, vec_sum, 1.0, "[:, ",
                                  o + kErrorIndex, "]");
        else
          detail::throw_sum_check(function, name, kDesc, vec_sum, 1.0, "[",
                                  o + kErrorIndex, ",:]");
      }
    }
  }
}

template <typename T>
inline void check_stochastic_column(const char* function, const char* name,
                                    const T& theta) {
  check_stochastic_impl<true>(function, name, theta);
}

template <typename T>
inline void check_stochastic_row(const char* function, const char* name,
                                 const T& theta) {
  check_stochastic_impl<false>(function, name, theta);
}

template <bool Strict, typename T>
inline void check_pos_def_impl(const char* function, const char* name,
                               const T& y) {
  constexpr const char* kMsg =
      Strict ? "is not positive definite." : "is not positive semi-definite.";
  check_symmetric(function, name, y);
  check_positive(function, name, "rows", static_cast<int>(y.rows()));
  check_not_nan(function, name, y);
  if (STANLI_CHECKS_UNLIKELY(
          y.rows() == 1 &&
          !(Strict ? (detail::scalar_val(y(0, 0)) > kConstraintTolerance)
                   : (detail::scalar_val(y(0, 0)) >= 0.0)))) {
    throw_domain_error(function, name, kMsg, "");
  }
  const Eigen::LDLT<Eigen::MatrixXd> cholesky =
      Eigen::MatrixXd(y.derived()).ldlt();
  const bool bad = cholesky.info() != Eigen::Success ||
                   (Strict ? (!cholesky.isPositive() ||
                              (cholesky.vectorD().array() <= 0.0).any())
                           : (cholesky.vectorD().array() < 0.0).any());
  if (STANLI_CHECKS_UNLIKELY(bad)) throw_domain_error(function, name, kMsg, "");
}

template <typename T>
inline void check_pos_definite(const char* function, const char* name,
                               const T& y) {
  check_pos_def_impl<true>(function, name, y);
}

template <typename T>
inline void check_pos_semidefinite(const char* function, const char* name,
                                   const T& y) {
  check_pos_def_impl<false>(function, name, y);
}

template <typename T>
inline void check_cov_matrix(const char* function, const char* name,
                             const T& y) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (const auto& yi : y) check_cov_matrix(function, name, yi);
  } else {
    check_pos_definite(function, name, y);
  }
}

template <typename T>
inline void check_corr_matrix(const char* function, const char* name,
                              const T& y) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (const auto& yi : y) check_corr_matrix(function, name, yi);
  } else {
    check_square(function, name, y);
    if (y.size() == 0) return;
    for (Eigen::Index k = 0; k < y.rows(); ++k) {
      const double d = detail::scalar_val(y(k, k));
      if (STANLI_CHECKS_UNLIKELY(
              !(std::fabs(d - 1.0) <= kConstraintTolerance))) {
        detail::throw_corr_matrix_diag(function, name, k, d);
      }
    }
    check_pos_definite(function, name, y);
  }
}

template <typename T>
inline void check_cholesky_factor(const char* function, const char* name,
                                  const T& y) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (size_t i = 0; i < y.size(); ++i) {
      check_cholesky_factor(function, detail::make_iter_name(name, i).c_str(),
                            y[i]);
    }
  } else {
    check_less_or_equal(function, "columns and rows of Cholesky factor",
                        y.cols(), y.rows());
    check_positive(function, "columns of Cholesky factor",
                   static_cast<int>(y.cols()));
    check_lower_triangular(function, name, y);
    check_positive(function, name, y.diagonal());
  }
}

template <typename T>
inline void check_cholesky_factor_corr(const char* function, const char* name,
                                       const T& y) {
  if constexpr (detail::is_std_vector_v<T>) {
    for (size_t i = 0; i < y.size(); ++i) {
      check_cholesky_factor_corr(function,
                                 detail::make_iter_name(name, i).c_str(), y[i]);
    }
  } else {
    check_square(function, name, y);
    check_lower_triangular(function, name, y);
    check_positive(function, name, y.diagonal());
    for (Eigen::Index i = 0; i < y.rows(); ++i) {
      check_unit_vector(function, name, y.row(i));
    }
  }
}

template <typename T_omega, typename T_Gamma, typename T_rho>
inline void hmm_check(const T_omega& log_omegas, const T_Gamma& Gamma,
                      const T_rho& rho, const char* function) {
  const int n_states = static_cast<int>(log_omegas.rows());
  check_consistent_size(function, "rho", rho, static_cast<size_t>(n_states));
  check_square(function, "Gamma", Gamma);
  check_nonzero_size(function, "Gamma", Gamma);
  check_multiplicable(function, "Gamma", Gamma, "log_omegas", log_omegas);
  check_simplex(function, "rho", rho);
  for (Eigen::Index i = 0; i < Gamma.rows(); ++i) {
    check_simplex(function, "Gamma[i, ]", Gamma.row(i));
  }
}

}  // namespace stanli::checks

#endif
