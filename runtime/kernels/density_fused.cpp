#include "density_fused.hpp"
#include <stanli/pairwise_sum.hpp>

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/sum.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace stanli {
namespace dens {
namespace {

#ifndef STANLI_FUSED_ONLY
std::atomic<int> g_enabled{-1};
thread_local std::size_t g_calls = 0;
inline void count_call() { ++g_calls; }
#else
inline void count_call() {}
#endif
thread_local std::size_t g_batched_lanes = 0;

using VecView = Eigen::Map<const Eigen::Array<double, -1, 1>>;
using OutView = Eigen::Map<Eigen::Array<double, -1, 1>>;

struct Out {
  double* buf[3];
  int64_t len[3];
  double* connected;
  double* value;
};

template <typename F>
void with_view(const Desc& d, F&& f) {
  if (d.len == 1)
    f(d.data[0]);
  else
    f(VecView(d.data, d.len));
}

template <typename T>
constexpr bool is_scalar_v = std::is_arithmetic_v<T>;

template <typename T>
std::size_t size_of(const T& x) {
  if constexpr (is_scalar_v<T>)
    return 1;
  else
    return static_cast<std::size_t>(x.size());
}

template <typename T>
bool any_nan(const T& x) {
  if constexpr (is_scalar_v<T>)
    return std::isnan(x);
  else
    return x.isNaN().any();
}

template <typename T>
bool all_finite(const T& x) {
  if constexpr (is_scalar_v<T>)
    return std::isfinite(x);
  else
    return x.isFinite().all();
}

template <typename T>
bool all_positive(const T& x) {
  if constexpr (is_scalar_v<T>)
    return x > 0;
  else
    return (x > 0.0).all();
}

template <typename T>
bool all_positive_finite(const T& x) {
  return all_positive(x) && all_finite(x);
}

template <typename T>
bool all_nonnegative(const T& x) {
  if constexpr (is_scalar_v<T>)
    return x >= 0;
  else
    return (x >= 0.0).all();
}

template <typename T>
bool all_unit_interval(const T& x) {
  if constexpr (is_scalar_v<T>)
    return x >= 0 && x <= 1;
  else
    return ((x >= 0.0) && (x <= 1.0)).all();
}

template <typename T>
bool any_zero(const T& x) {
  if constexpr (is_scalar_v<T>)
    return x == 0;
  else
    return x.size() != 0 && x.minCoeff() == 0.0;
}

template <typename T>
bool clear_finite(const T& x) {
  if constexpr (is_scalar_v<T>)
    return std::isfinite(x);
  else
    return (x - x).sum() == 0.0;
}

template <typename T>
bool clear_positive_finite(const T& x) {
  if constexpr (is_scalar_v<T>)
    return std::isfinite(x) && x > 0;
  else
    return clear_finite(x) && (x.size() == 0 || x.minCoeff() > 0.0);
}

template <typename T>
bool clear_nonnegative_finite(const T& x) {
  if constexpr (is_scalar_v<T>)
    return std::isfinite(x) && x >= 0;
  else
    return clear_finite(x) && (x.size() == 0 || x.minCoeff() >= 0.0);
}

template <typename T>
bool clear_unit_interval(const T& x) {
  if constexpr (is_scalar_v<T>)
    return x >= 0 && x <= 1;
  else
    return clear_finite(x) &&
           (x.size() == 0 || (x.minCoeff() >= 0.0 && x.maxCoeff() <= 1.0));
}

template <typename T>
auto inv_of(const T& x) {
  if constexpr (is_scalar_v<T>)
    return 1.0 / x;
  else
    return x.inverse();
}

template <typename T>
auto log_of(const T& x) {
  if constexpr (is_scalar_v<T>)
    return std::log(x);
  else
    return x.log();
}

template <typename T>
auto square_of(const T& x) {
  if constexpr (is_scalar_v<T>)
    return x * x;
  else
    return x.square();
}

template <typename Arg, typename E>
void put(double* buf, int64_t len, const E& e) {
  if constexpr (is_scalar_v<Arg>)
    buf[0] = stan::math::sum(e);
  else
    OutView(buf, len) = e;
}

// The sum of the terms t[0..n), which it overwrites. Up to kTermBlocksFrom
// terms it is pairwise_sum, which adds up to kPairwiseBlock terms one at a
// time, so that a short vector call has the bits of the scalar calls that it
// replaces. A longer sum goes in blocks of kTermBlock terms: in a block, lane
// j adds every fourth term from term j on, the lanes are combined as
// (l0 + l1) + (l2 + l3), and the block sums are added pairwise, neighbours
// first (add_block_sums). The lanes vectorize, and the result does not depend
// on the vector width. Measured on normal terms, both forms are within 2 ULP
// of the exact sum of the terms, at a mean of 0.4 ULP.
inline constexpr Eigen::Index kTermBlock = 32;
inline constexpr Eigen::Index kTermBlocksFrom = 8 * kPairwiseBlock;

double add_block_sums(double* b, Eigen::Index blocks) {
  while (blocks > 1) {
    const Eigen::Index half = blocks / 2;
    for (Eigen::Index j = 0; j < half; ++j) b[j] = b[2 * j] + b[2 * j + 1];
    if (blocks % 2 != 0) b[half] = b[blocks - 1];
    blocks = half + blocks % 2;
  }
  return b[0];
}

double sum_of_terms(double* t, Eigen::Index n) {
  // One term is returned as it is: pairwise_sum starts from +0.0, which
  // would turn a term of -0.0 into +0.0.
  if (n <= kTermBlocksFrom) return n == 1 ? t[0] : pairwise_sum(t, n);
  Eigen::Index blocks = 0;
  for (Eigen::Index start = 0; start < n; start += kTermBlock) {
    const Eigen::Index m = std::min(kTermBlock, n - start);
    const double* x = t + start;
    double lane[4] = {};
    Eigen::Index i = 0;
    for (; i + 4 <= m; i += 4)
      for (int j = 0; j < 4; ++j) lane[j] += x[i + j];
    for (int j = 0; i < m; ++i, ++j) lane[j] += x[i];
    t[blocks++] = (lane[0] + lane[1]) + (lane[2] + lane[3]);
  }
  return add_block_sums(t, blocks);
}

// The log density element by element: each part is added to every element's
// term in turn, and the terms are added at the end (sum_of_terms). Stan Math
// adds each part over all the elements first, and those sums can cancel. A
// scalar part is the same for every element. With one element, the term
// takes the same operations in the same order as Stan Math's scalar call.
// The terms start at zero; the buffer is written by the first part, and when
// every argument is a scalar (Scalar) the one term is a double.
template <bool Scalar>
class Terms {
 public:
  Terms(double* buf, Eigen::Index n) : t_(buf, n) {}
  template <typename E>
  void set(const E& e) {
    if constexpr (is_scalar_v<E>)
      t_.setConstant(e);
    else
      t_ = e;
    written_ = true;
  }
  template <typename E>
  void add(const E& e) {
    if (written_)
      t_ += e;
    else
      set(0.0 + e);
  }
  template <typename E>
  void sub(const E& e) {
    if (written_)
      t_ -= e;
    else
      set(0.0 - e);
  }
  double total() {
    if (!written_) return 0.0;
    return sum_of_terms(t_.data(), t_.size());
  }

 private:
  Eigen::Map<Eigen::ArrayXd> t_;
  bool written_ = false;
};

template <>
class Terms<true> {
 public:
  Terms(double*, Eigen::Index) {}
  void set(double e) { t_ = e; }
  void add(double e) { t_ += e; }
  void sub(double e) { t_ -= e; }
  double total() const { return t_; }

 private:
  double t_ = 0.0;
};

// The terms e, added as sum_of_terms adds them. Where Eigen evaluates e in
// packets of up to four elements, the lanes take the packets as they come and
// the terms are not stored: each element has the value that assigning e to an
// aligned array gives it (packets up to the last whole one, then one element
// at a time), and the sum has the same bits as storing the terms and calling
// sum_of_terms. buf then holds only the block sums.
template <typename E>
double sum_terms(const E& e, double* buf, Eigen::Index n) {
  if constexpr (is_scalar_v<E>) {
    return e;
  } else {
    using Packet = typename Eigen::internal::packet_traits<double>::type;
    // packet_traits gives the lane count of Packet without naming the
    // vector type as a class template argument, which GCC warns drops its
    // attributes (-Wignored-attributes).
    constexpr int P = Eigen::internal::packet_traits<double>::size;
    static_assert(sizeof(Packet) == P * sizeof(double));
    using Eval = Eigen::internal::evaluator<E>;
    if constexpr ((Eval::Flags & Eigen::PacketAccessBit) != 0 && P <= 4 &&
                  4 % P == 0) {
      if (n > kTermBlocksFrom) {
        const Eval ev(e);
        const Eigen::Index packed = n - n % P;
        Eigen::Index blocks = 0;
        for (Eigen::Index start = 0; start < n; start += kTermBlock) {
          const Eigen::Index end = std::min(start + kTermBlock, n);
          Packet lanes[4 / P];
          for (Packet& l : lanes) l = Eigen::internal::pset1<Packet>(0.0);
          Eigen::Index i = start;
          for (; i + 4 <= std::min(end, packed); i += 4)
            for (int k = 0; k < 4 / P; ++k)
              lanes[k] = Eigen::internal::padd(
                  lanes[k],
                  ev.template packet<Eigen::Unaligned, Packet>(i + k * P));
          alignas(64) double lane[4], packet[P];
          for (int k = 0; k < 4 / P; ++k)
            Eigen::internal::pstore(lane + k * P, lanes[k]);
          for (int j = 0; i < end; ++i, ++j) {
            if (i < packed) {
              Eigen::internal::pstore(
                  packet,
                  ev.template packet<Eigen::Unaligned, Packet>(i - i % P));
              lane[j] += packet[i % P];
            } else {
              lane[j] += ev.coeff(i);
            }
          }
          buf[blocks++] = (lane[0] + lane[1]) + (lane[2] + lane[3]);
        }
        return add_block_sums(buf, blocks);
      }
    }
    Eigen::Map<Eigen::ArrayXd>(buf, n) = e;
    return sum_of_terms(buf, n);
  }
}

template <typename... T>
using TermsOf = Terms<(is_scalar_v<T> && ...)>;

void zero_result(const Out& o) {
  *o.value = 0.0;
  for (int k = 0; k < 3; ++k)
    if (o.buf[k] != nullptr)
      std::fill_n(o.buf[k], static_cast<std::size_t>(o.len[k]), 0.0);
  *o.connected = 0.0;
}

void finish(const Out& o, double logp, unsigned mask) {
  if (mask == 0) {
    zero_result(o);
    *o.value = logp;
    return;
  }
  *o.value = logp;
  *o.connected = 1.0;
}

void log_zero_result(const Out& o, unsigned mask) {
  if (mask == 0) {
    zero_result(o);
    *o.value = stan::math::LOG_ZERO;
    return;
  }
  for (int k = 0; k < 3; ++k)
    if (((mask >> k) & 1u) != 0)
      std::fill_n(o.buf[k], static_cast<std::size_t>(o.len[k]), 0.0);
  *o.value = stan::math::LOG_ZERO;
  *o.connected = 1.0;
}

template <typename Y, typename M, typename S>
bool size_zero_any(const Y& y, const M& mu, const S& sigma) {
  return size_of(y) == 0 || size_of(mu) == 0 || size_of(sigma) == 0;
}

template <typename Y, typename M, typename S>
std::size_t max_size_of(const Y& y, const M& mu, const S& sigma) {
  return std::max({size_of(y), size_of(mu), size_of(sigma)});
}

template <typename T>
void note_size(const T& x, bool& have, std::size_t& first, bool& match) {
  if constexpr (!is_scalar_v<T>) {
    const std::size_t s = size_of(x);
    if (!have) {
      have = true;
      first = s;
    } else if (s != first) {
      match = false;
    }
  }
}

template <typename Y, typename M, typename S>
void check_sizes(const char* function, const Y& y, const M& mu, const S& sigma,
                 const char* mu_name = "Location parameter",
                 const char* sigma_name = "Scale parameter") {
  bool have = false, match = true;
  std::size_t first = 0;
  note_size(y, have, first, match);
  note_size(mu, have, first, match);
  note_size(sigma, have, first, match);
  if (!match)
    stan::math::check_consistent_sizes(function, "Random variable", y, mu_name,
                                       mu, sigma_name, sigma);
}

double* aligned_tls_work(std::size_t count) {
  thread_local std::vector<double> buf;
  const std::size_t need = count + 8;
  if (buf.size() < need) buf.resize(need);
  double* p = buf.data();
  while (reinterpret_cast<std::uintptr_t>(p) % 64 != 0) ++p;
  return p;
}

template <typename Y, typename M, typename S>
void normal_summed(const Y& y, const M& mu, const S& sigma, unsigned mask,
                   bool propto, const Out& o, double* work) {
  static constexpr const char* function = "normal_lpdf";
  check_sizes(function, y, mu, sigma);
  const bool ya = (mask & 1u) != 0, ma = (mask & 2u) != 0,
             sa = (mask & 4u) != 0;
  // Single-pass 4-way SIMD/FMA fast path for the common vector-y / scalar-sigma
  // case: fuses finite check, standardized residual, vector partials, and
  // 4-lane pairwise block reduction into one L1 pass. Any non-finite
  // intermediate falls through to Stan Math's exact check/edge-case path below.
  if constexpr (!is_scalar_v<Y> && is_scalar_v<S>) {
    const std::size_t N = max_size_of(y, mu, sigma);
    if (static_cast<Eigen::Index>(N) > kTermBlocksFrom &&
        !size_zero_any(y, mu, sigma) && !(propto && mask == 0) &&
        std::isfinite(sigma) && sigma > 0.0) {
      const double inv_sigma = 1.0 / sigma;
      const double* yp = y.data();
      double* dy = ya ? o.buf[0] : nullptr;
      double* dmu = ma ? o.buf[1] : nullptr;
      const Eigen::Index n = static_cast<Eigen::Index>(N);
      Eigen::Index blocks = 0;
      if constexpr (!is_scalar_v<M>) {
        const double* mup = mu.data();
        for (Eigen::Index start = 0; start < n; start += kTermBlock) {
          const Eigen::Index end = std::min(start + kTermBlock, n);
          double lane[4] = {};
          Eigen::Index i = start;
          for (; i + 4 <= end; i += 4) {
            for (int j = 0; j < 4; ++j) {
              const double d = (yp[i + j] - mup[i + j]) * inv_sigma;
              lane[j] += d * d;
              if (ya || ma) {
                const double g = inv_sigma * d;
                if (ya) dy[i + j] = -g;
                if (ma) dmu[i + j] = g;
              }
            }
          }
          for (int j = 0; i < end; ++i, ++j) {
            const double d = (yp[i] - mup[i]) * inv_sigma;
            lane[j] += d * d;
            if (ya || ma) {
              const double g = inv_sigma * d;
              if (ya) dy[i] = -g;
              if (ma) dmu[i] = g;
            }
          }
          work[blocks++] = (lane[0] + lane[1]) + (lane[2] + lane[3]);
        }
      } else {
        const double mu0 = mu;
        if (std::isfinite(mu0)) {
          for (Eigen::Index start = 0; start < n; start += kTermBlock) {
            const Eigen::Index end = std::min(start + kTermBlock, n);
            double lane[4] = {};
            Eigen::Index i = start;
            for (; i + 4 <= end; i += 4) {
              for (int j = 0; j < 4; ++j) {
                const double d = (yp[i + j] - mu0) * inv_sigma;
                lane[j] += d * d;
                if (ya) dy[i + j] = -(inv_sigma * d);
              }
            }
            for (int j = 0; i < end; ++i, ++j) {
              const double d = (yp[i] - mu0) * inv_sigma;
              lane[j] += d * d;
              if (ya) dy[i] = -(inv_sigma * d);
            }
            work[blocks++] = (lane[0] + lane[1]) + (lane[2] + lane[3]);
          }
        } else {
          blocks = -1;
        }
      }
      if (blocks > 0) {
        const double sum_d2 = add_block_sums(work, blocks);
        if (std::isfinite(sum_d2)) {
          double logp = -0.5 * sum_d2;
          if (!propto)
            logp += static_cast<double>(N) *
                    (stan::math::NEG_LOG_SQRT_TWO_PI - std::log(sigma));
          else if (sa)
            logp -= static_cast<double>(N) * std::log(sigma);
          if constexpr (is_scalar_v<M>) {
            if (ma) {
              const auto y_scaled = (y - mu) * inv_sigma;
              put<M>(o.buf[1], o.len[1], inv_sigma * y_scaled);
            }
          }
          if (sa) {
            const auto y_scaled = (y - mu) * inv_sigma;
            put<S>(o.buf[2], o.len[2],
                   inv_sigma * (y_scaled * y_scaled) - inv_sigma);
          }
          finish(o, logp, mask);
          return;
        }
      }
    }
  }
  if (!(clear_finite(y) && clear_finite(mu) && clear_positive_finite(sigma)) &&
      (any_nan(y) || !all_finite(mu) || !all_positive(sigma))) {
    stan::math::check_not_nan(function, "Random variable", y);
    stan::math::check_finite(function, "Location parameter", mu);
    stan::math::check_positive(function, "Scale parameter", sigma);
  }
  if (size_zero_any(y, mu, sigma) || (propto && mask == 0)) {
    zero_result(o);
    return;
  }
  const std::size_t N = max_size_of(y, mu, sigma);
  const auto inv_sigma = inv_of(sigma);
  const auto y_scaled = (y - mu) * inv_sigma;
  const auto y_scaled_sq = y_scaled * y_scaled;
  const Eigen::Index n = static_cast<Eigen::Index>(N);
  const auto base = -0.5 * y_scaled_sq;
  const double logp =
      !propto
          ? sum_terms(base + stan::math::NEG_LOG_SQRT_TWO_PI - log_of(sigma),
                      work, n)
      : sa ? sum_terms(base - log_of(sigma), work, n)
           : sum_terms(base, work, n);
  if (mask != 0) {
    const auto scaled_diff = inv_sigma * y_scaled;
    if (ya) put<Y>(o.buf[0], o.len[0], -scaled_diff);
    if (sa) put<S>(o.buf[2], o.len[2], inv_sigma * y_scaled_sq - inv_sigma);
    if (ma) put<M>(o.buf[1], o.len[1], scaled_diff);
  }
  finish(o, logp, mask);
}

template <typename Y, typename M, typename S>
void cauchy_summed(const Y& y, const M& mu, const S& sigma, unsigned mask,
                   bool propto, const Out& o, double* work) {
  static constexpr const char* function = "cauchy_lpdf";
  check_sizes(function, y, mu, sigma);
  if (size_zero_any(y, mu, sigma) || (propto && mask == 0)) {
    zero_result(o);
    return;
  }
  if (!(clear_finite(y) && clear_finite(mu) && clear_positive_finite(sigma)) &&
      (any_nan(y) || !all_finite(mu) || !all_positive_finite(sigma))) {
    stan::math::check_not_nan(function, "Random variable", y);
    stan::math::check_finite(function, "Location parameter", mu);
    stan::math::check_positive_finite(function, "Scale parameter", sigma);
  }
  const bool ya = (mask & 1u) != 0, ma = (mask & 2u) != 0,
             sa = (mask & 4u) != 0;
  const std::size_t N = max_size_of(y, mu, sigma);
  const auto inv_sigma = inv_of(sigma);
  const auto y_minus_mu = y - mu;
  TermsOf<Y, M, S> terms(work, static_cast<Eigen::Index>(N));
  terms.sub(stan::math::log1p(square_of(y_minus_mu * inv_sigma)));
  if (!propto) terms.sub(stan::math::LOG_PI);
  if (!propto || sa) terms.sub(log_of(sigma));
  const double logp = terms.total();
  if (mask != 0) {
    const auto sigma_squared = square_of(sigma);
    const auto y_minus_mu_squared = square_of(y_minus_mu);
    if (ya || ma) {
      const auto emit = [&](const auto& mu_deriv) {
        if (ya) {
          if constexpr (is_scalar_v<Y>)
            o.buf[0][0] = -stan::math::sum(mu_deriv);
          else
            OutView(o.buf[0], o.len[0]) = -mu_deriv;
        }
        if (ma) put<M>(o.buf[1], o.len[1], mu_deriv);
      };
      const auto expr = 2 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
      if constexpr (is_scalar_v<Y> && is_scalar_v<M> && is_scalar_v<S>) {
        emit(expr);
      } else if (ya && ma) {
        constexpr Eigen::Index kStack = 512;
        if (static_cast<Eigen::Index>(N) <= kStack) {
          alignas(64) double buf[kStack];
          Eigen::Map<Eigen::ArrayXd, Eigen::Aligned64> a(
              buf, static_cast<Eigen::Index>(N));
          a = expr;
          emit(a);
        } else {
          const Eigen::ArrayXd a = expr;
          emit(a);
        }
      } else {
        emit(expr);
      }
    }
    if (sa)
      put<S>(o.buf[2], o.len[2],
             (y_minus_mu_squared - sigma_squared) * inv_sigma /
                 (sigma_squared + y_minus_mu_squared));
  }
  finish(o, logp, mask);
}

template <typename E>
auto materialize(const E& e, double* buf, Eigen::Index n) {
  if constexpr (is_scalar_v<E>) {
    return e;
  } else {
    Eigen::Map<Eigen::ArrayXd, Eigen::Aligned64> a(buf, n);
    a = e;
    return a;
  }
}

template <typename E, typename F>
void with_ref(bool materialized, const E& e, double* buf, Eigen::Index n,
              F&& f) {
  if (materialized)
    f(materialize(e, buf, n));
  else
    f(e);
}

template <typename Y, typename M, typename S>
void lognormal_summed(const Y& y, const M& mu, const S& sigma, unsigned mask,
                      bool propto, const Out& o, double* work,
                      Eigen::Index stride) {
  static constexpr const char* function = "lognormal_lpdf";
  check_sizes(function, y, mu, sigma);
  if (!(clear_nonnegative_finite(y) && clear_finite(mu) &&
        clear_positive_finite(sigma)) &&
      (!all_nonnegative(y) || !all_finite(mu) || !all_positive_finite(sigma))) {
    stan::math::check_nonnegative(function, "Random variable", y);
    stan::math::check_finite(function, "Location parameter", mu);
    stan::math::check_positive_finite(function, "Scale parameter", sigma);
  }
  if (size_zero_any(y, mu, sigma) || (propto && mask == 0)) {
    zero_result(o);
    return;
  }
  const bool ya = (mask & 1u) != 0, ma = (mask & 2u) != 0,
             sa = (mask & 4u) != 0;
  if (any_zero(y)) {
    log_zero_result(o, mask);
    return;
  }
  const std::size_t N = max_size_of(y, mu, sigma);
  const Eigen::Index n = static_cast<Eigen::Index>(N);
  const auto inv_sigma = inv_of(sigma);
  const auto inv_sigma_sq = square_of(inv_sigma);
  with_ref(!propto || ya, log_of(y), work, n, [&](const auto& log_y) {
    const auto logy_m_mu = materialize(log_y - mu, work + stride, n);
    const auto base = stan::math::NEG_LOG_SQRT_TWO_PI -
                      0.5 * (square_of(logy_m_mu) * inv_sigma_sq);
    double* t = work + 3 * stride;
    const double logp =
        !propto || sa
            ? (!propto || ya ? sum_terms(base - log_of(sigma) - log_y, t, n)
                             : sum_terms(base - log_of(sigma), t, n))
            : (!propto || ya ? sum_terms(base - log_y, t, n)
                             : sum_terms(base, t, n));
    if (mask != 0) {
      const int active =
          static_cast<int>(ya) + static_cast<int>(ma) + static_cast<int>(sa);
      with_ref(active >= 2, logy_m_mu * inv_sigma_sq, work + 2 * stride, n,
               [&](const auto& logy_m_mu_div_sigma) {
                 if (ya)
                   put<Y>(o.buf[0], o.len[0], -(1 + logy_m_mu_div_sigma) / y);
                 if (ma) put<M>(o.buf[1], o.len[1], logy_m_mu_div_sigma);
                 if (sa)
                   put<S>(o.buf[2], o.len[2],
                          (logy_m_mu_div_sigma * logy_m_mu - 1) * inv_sigma);
               });
    }
    finish(o, logp, mask);
  });
}

template <typename T>
auto log1m_of(const T& x) {
  return stan::math::log1m(x);
}

template <typename Y, typename A, typename B>
void beta_summed(const Y& y, const A& alpha, const B& beta, unsigned mask,
                 bool propto, const Out& o, double* work, Eigen::Index stride) {
  static constexpr const char* function = "beta_lpdf";
  check_sizes(function, y, alpha, beta, "First shape parameter",
              "Second shape parameter");
  if (size_zero_any(y, alpha, beta)) {
    zero_result(o);
    return;
  }
  if (!(clear_positive_finite(alpha) && clear_positive_finite(beta) &&
        clear_unit_interval(y)) &&
      (!all_positive_finite(alpha) || !all_positive_finite(beta) ||
       !all_unit_interval(y))) {
    stan::math::check_positive_finite(function, "First shape parameter", alpha);
    stan::math::check_positive_finite(function, "Second shape parameter", beta);
    stan::math::check_bounded(function, "Random variable", y, 0, 1);
  }
  if (propto && mask == 0) {
    zero_result(o);
    return;
  }
  const bool ya = (mask & 1u) != 0, aa = (mask & 2u) != 0,
             ba = (mask & 4u) != 0;
  const std::size_t N = max_size_of(y, alpha, beta);
  const Eigen::Index n = static_cast<Eigen::Index>(N);
  const auto log_y = materialize(log_of(y), work, n);
  const auto log1m_y = materialize(log1m_of(y), work + stride, n);
  TermsOf<Y, A, B> terms(work + 3 * stride, n);
  if (!propto || aa) terms.sub(stan::math::lgamma(alpha));
  if (!propto || ba) terms.sub(stan::math::lgamma(beta));
  if (!propto || ya || aa) terms.add((alpha - 1.0) * log_y);
  if (!propto || ya || ba) terms.add((beta - 1.0) * log1m_y);
  if (ya) put<Y>(o.buf[0], o.len[0], (alpha - 1) / y + (beta - 1) / (y - 1));
  if (!propto || aa || ba) {
    const auto alpha_beta = alpha + beta;
    terms.add(stan::math::lgamma(alpha_beta));
    if (aa || ba) {
      with_ref(
          aa && ba, stan::math::digamma(alpha_beta), work + 2 * stride, n,
          [&](const auto& digamma_alpha_beta) {
            if (aa)
              put<A>(o.buf[1], o.len[1],
                     log_y + digamma_alpha_beta - stan::math::digamma(alpha));
            if (ba)
              put<B>(o.buf[2], o.len[2],
                     log1m_y + digamma_alpha_beta - stan::math::digamma(beta));
          });
    }
  }
  finish(o, terms.total(), mask);
}

template <typename Y, typename A, typename B>
void gamma_summed(const Y& y, const A& alpha, const B& beta, unsigned mask,
                  bool propto, const Out& o, double* work,
                  Eigen::Index stride) {
  static constexpr const char* function = "gamma_lpdf";
  check_sizes(function, y, alpha, beta, "Shape parameter",
              "Inverse scale parameter");
  if (!(clear_positive_finite(y) && clear_positive_finite(alpha) &&
        clear_positive_finite(beta)) &&
      (!all_positive_finite(y) || !all_positive_finite(alpha) ||
       !all_positive_finite(beta))) {
    stan::math::check_positive_finite(function, "Random variable", y);
    stan::math::check_positive_finite(function, "Shape parameter", alpha);
    stan::math::check_positive_finite(function, "Inverse scale parameter",
                                      beta);
  }
  if (size_zero_any(y, alpha, beta) || (propto && mask == 0)) {
    zero_result(o);
    return;
  }
  const bool ya = (mask & 1u) != 0, aa = (mask & 2u) != 0,
             ba = (mask & 4u) != 0;
  const std::size_t N = max_size_of(y, alpha, beta);
  const Eigen::Index n = static_cast<Eigen::Index>(N);
  TermsOf<Y, A, B> terms(work + 2 * stride, n);
  if (!propto || aa) terms.set(-stan::math::lgamma(alpha));
  with_ref(!aa, log_of(y), work, n, [&](const auto& log_y) {
    if (!propto || aa || ba) {
      with_ref(aa, log_of(beta), work + stride, n, [&](const auto& log_beta) {
        terms.add(alpha * log_beta);
        if (aa)
          put<A>(o.buf[1], o.len[1],
                 log_beta + log_y - stan::math::digamma(alpha));
      });
    }
    if (!propto || ya || aa) terms.add((alpha - 1.0) * log_y);
  });
  if (!propto || ya || ba) terms.sub(beta * y);
  if (ya) put<Y>(o.buf[0], o.len[0], (alpha - 1) / y - beta);
  if (ba) put<B>(o.buf[2], o.len[2], alpha / beta - y);
  finish(o, terms.total(), mask);
}

struct OrderedOut {
  double* lambda_buf;
  int64_t lambda_len;
  double* cut_buf;
  int64_t cut_len;
  double* connected;
  double* value;
};

void zero_ordered(const OrderedOut& o) {
  *o.value = 0.0;
  std::fill_n(o.lambda_buf, static_cast<std::size_t>(o.lambda_len), 0.0);
  std::fill_n(o.cut_buf, static_cast<std::size_t>(o.cut_len), 0.0);
  *o.connected = 0.0;
}

template <typename Lambda>
void ordered_logistic_summed(const Lambda& lambda_val, const int* y,
                             Eigen::Index N, int K, const double* cut,
                             double* work, const OrderedOut& o) {
  using Arr = Eigen::Map<Eigen::ArrayXd, Eigen::Aligned64>;
  const Eigen::Index S = (N + 7) & ~Eigen::Index{7};
  Arr cuts_y1(work, N), cuts_y2(work + S, N), cut1(work + 2 * S, N),
      cut2(work + 3 * S, N), exp_m_abs_cut1(work + 4 * S, N),
      exp_m_abs_cut2(work + 5 * S, N), exp_cuts_diff(work + 6 * S, N),
      inv_logit_neg_cut2(work + 7 * S, N), inv_logit_neg_cut1(work + 8 * S, N),
      d1(work + 9 * S, N), d2(work + 10 * S, N);
  for (Eigen::Index i = 0; i < N; ++i) {
    const int c = y[i];
    cuts_y1(i) = c != K ? cut[c - 1] : INFINITY;
    cuts_y2(i) = c != 1 ? cut[c - 2] : -INFINITY;
  }
  cut2 = lambda_val - cuts_y2;
  cut1 = lambda_val - cuts_y1;
  auto m_log_1p_exp_cut1 =
      (cut1 > 0.0).select(-cut1, 0) - (-cut1.abs()).exp().log1p();
  auto m_log_1p_exp_m_cut2 =
      (cut2 <= 0.0).select(cut2, 0) - (-cut2.abs()).exp().log1p();
  Eigen::Map<const Eigen::Matrix<int, Eigen::Dynamic, 1>> y_vec(y, N);
  auto log1m_exp_cuts_diff = stan::math::log1m_exp(cut1 - cut2);
  // d1 holds each observation's term until the partials need it.
  d1 = y_vec.cwiseEqual(1).select(
      m_log_1p_exp_cut1,
      y_vec.cwiseEqual(K).select(
          m_log_1p_exp_m_cut2,
          m_log_1p_exp_m_cut2 + log1m_exp_cuts_diff + m_log_1p_exp_cut1));
  for (Eigen::Index i = 0; i < N; ++i) {
    if (y[i] != 1 && y[i] != K && cut1(i) == cut2(i) &&
        cuts_y2(i) < cuts_y1(i)) {
      const double delta = cuts_y2(i) - cuts_y1(i);
      const double em1 = std::expm1(delta);
      const double l1m = std::log(-em1);
      d1(i) = (cut2(i) <= 0.0 ? cut2(i) : 0.0) -
              std::log1p(std::exp(-std::abs(cut2(i)))) + l1m +
              (cut1(i) > 0.0 ? -cut1(i) : 0.0) -
              std::log1p(std::exp(-std::abs(cut1(i))));
    }
  }
  const double logp = pairwise_sum(d1.data(), N);
  exp_m_abs_cut1 = (-cut1.abs()).exp();
  exp_m_abs_cut2 = (-cut2.abs()).exp();
  exp_cuts_diff = stan::math::exp(cuts_y2 - cuts_y1);
  inv_logit_neg_cut2 = (cut2 > 0).select(exp_m_abs_cut2 / (1 + exp_m_abs_cut2),
                                         1 / (1 + exp_m_abs_cut2));
  inv_logit_neg_cut1 = (cut1 > 0).select(exp_m_abs_cut1 / (1 + exp_m_abs_cut1),
                                         1 / (1 + exp_m_abs_cut1));
  d1 = inv_logit_neg_cut2 - exp_cuts_diff / (exp_cuts_diff - 1);
  d2 = 1 / (1 - exp_cuts_diff) - inv_logit_neg_cut1;
  bool close_cuts = false;
  for (Eigen::Index i = 0; i < N; ++i) {
    if (exp_cuts_diff(i) == 1.0 && cuts_y2(i) < cuts_y1(i)) {
      close_cuts = true;
      const double em1 = std::expm1(cuts_y2(i) - cuts_y1(i));
      d1(i) = inv_logit_neg_cut2(i) - (1.0 + em1) / em1;
      d2(i) = -1.0 / em1 - inv_logit_neg_cut1(i);
    }
  }
  if (o.lambda_len == 1) {
    o.lambda_buf[0] = close_cuts ? inv_logit_neg_cut2.coeff(0) +
                                       inv_logit_neg_cut1.coeff(0) - 1.0
                                 : d1.coeff(0) - d2.coeff(0);
  } else if (close_cuts) {
    for (Eigen::Index i = 0; i < N; ++i) {
      o.lambda_buf[i] =
          (exp_cuts_diff(i) == 1.0 && cuts_y2(i) < cuts_y1(i))
              ? inv_logit_neg_cut2(i) + inv_logit_neg_cut1(i) - 1.0
              : d1(i) - d2(i);
    }
  } else {
    OutView(o.lambda_buf, o.lambda_len) = d1 - d2;
  }
  // Observation i adds d2 to cut point y[i] - 1 and -d1 to cut point
  // y[i] - 2. With cut point j at sums[j + 1], the first and the last
  // category's missing cut points fall in sums[0] and sums[K], unused.
  thread_local std::vector<double> sums;
  sums.assign(static_cast<std::size_t>(K) + 1, 0.0);
  scatter_add(
      sums.data(), K + 1, 2 * N,
      [y](Eigen::Index k) { return y[k / 2] - k % 2; },
      [&](Eigen::Index k) {
        return k % 2 == 0 ? d2.coeff(k / 2) : -d1.coeff(k / 2);
      });
  std::copy(sums.begin() + 1, sums.begin() + K, o.cut_buf);
  *o.value = logp;
  *o.connected = 1.0;
}

struct Out4 {
  double* buf[4];
  int64_t len[4];
  double* connected;
  double* value;
};

void zero_result4(const Out4& o) {
  *o.value = 0.0;
  for (int k = 0; k < 4; ++k)
    std::fill_n(o.buf[k], static_cast<std::size_t>(o.len[k]), 0.0);
  *o.connected = 0.0;
}

template <typename Y, typename N, typename M, typename S>
void check_sizes4(const char* function, const Y& y, const N& nu, const M& mu,
                  const S& sigma) {
  bool have = false, match = true;
  std::size_t first = 0;
  note_size(y, have, first, match);
  note_size(nu, have, first, match);
  note_size(mu, have, first, match);
  note_size(sigma, have, first, match);
  if (!match)
    stan::math::check_consistent_sizes(
        function, "Random variable", y, "Degrees of freedom parameter", nu,
        "Location parameter", mu, "Scale parameter", sigma);
}

template <typename Y, typename Nu, typename M, typename S>
void student_t_summed(const Y& y, const Nu& nu, const M& mu, const S& sigma,
                      unsigned mask, bool propto, const Out4& o, double* work,
                      Eigen::Index stride) {
  static constexpr const char* function = "student_t_lpdf";
  check_sizes4(function, y, nu, mu, sigma);
  if (!(clear_finite(y) && clear_positive_finite(nu) && clear_finite(mu) &&
        clear_positive_finite(sigma)) &&
      (any_nan(y) || !all_positive_finite(nu) || !all_finite(mu) ||
       !all_positive_finite(sigma))) {
    stan::math::check_not_nan(function, "Random variable", y);
    stan::math::check_positive_finite(function, "Degrees of freedom parameter",
                                      nu);
    stan::math::check_finite(function, "Location parameter", mu);
    stan::math::check_positive_finite(function, "Scale parameter", sigma);
  }
  if (size_of(y) == 0 || size_of(nu) == 0 || size_of(mu) == 0 ||
      size_of(sigma) == 0 || (propto && mask == 0)) {
    zero_result4(o);
    return;
  }
  const bool ya = (mask & 1u) != 0, na = (mask & 2u) != 0,
             ma = (mask & 4u) != 0, sa = (mask & 8u) != 0;
  const std::size_t N =
      std::max({size_of(y), size_of(nu), size_of(mu), size_of(sigma)});
  const Eigen::Index n = static_cast<Eigen::Index>(N);
  const auto half_nu = 0.5 * nu;
  const auto square_y_scaled = stan::math::square((y - mu) / sigma);
  const auto sqn = materialize(square_y_scaled / nu, work, n);
  // Stan keeps log1p(sqn) lazy unless nu is active.
  TermsOf<Y, Nu, M, S> terms(work + 4 * stride, n);
  decltype(materialize(stan::math::log1p(sqn), work, n)) log1p_val = [&] {
    if constexpr (is_scalar_v<decltype(sqn)>)
      return na ? stan::math::log1p(sqn) : 0.0;
    else
      return Eigen::Map<Eigen::ArrayXd, Eigen::Aligned64>(work + stride, n);
  }();
  if (na) {
    if constexpr (!is_scalar_v<decltype(sqn)>)
      log1p_val = stan::math::log1p(sqn);
    terms.set(-((half_nu + 0.5) * log1p_val));
  } else {
    terms.set(-((half_nu + 0.5) * stan::math::log1p(sqn)));
  }
  if (!propto) terms.sub(stan::math::LOG_SQRT_PI);
  if (!propto || na) {
    terms.add(stan::math::lgamma(half_nu + 0.5) - stan::math::lgamma(half_nu) -
              0.5 * stan::math::log(nu));
  }
  if (!propto || sa) terms.sub(stan::math::log(sigma));
  const double logp = terms.total();
  if (mask != 0) {
    if (ya || ma) {
      const auto square_sigma = stan::math::square(sigma);
      const auto emit = [&](const auto& deriv_y_mu) {
        if (ya) put<Y>(o.buf[0], o.len[0], -deriv_y_mu);
        if (ma) put<M>(o.buf[2], o.len[2], deriv_y_mu);
      };
      const auto expr = (nu + 1) * (y - mu) / ((1 + sqn) * square_sigma * nu);
      if (ya && ma)
        emit(materialize(expr, work + 2 * stride, n));
      else
        emit(expr);
    }
    if (na || sa) {
      const auto emit = [&](const auto& rep_deriv) {
        if (na) {
          put<Nu>(o.buf[1], o.len[1],
                  0.5 * (stan::math::digamma(half_nu + 0.5) -
                         stan::math::digamma(half_nu) - log1p_val +
                         rep_deriv / nu));
        }
        if (sa) put<S>(o.buf[3], o.len[3], rep_deriv / sigma);
      };
      const auto expr = (nu + 1) * sqn / (1 + sqn) - 1;
      if (na && sa)
        emit(materialize(expr, work + 3 * stride, n));
      else
        emit(expr);
    }
    *o.value = logp;
    *o.connected = 1.0;
    return;
  }
  zero_result4(o);
  *o.value = logp;
}

template <typename Y, typename Nu, typename M, typename S>
void student_t_dispatch(const Y& y, const Nu& nu, const M& mu, const S& sigma,
                        unsigned mask, bool propto, const Out4& o,
                        std::size_t n) {
  constexpr Eigen::Index kStack = 512;
  const Eigen::Index stride =
      (static_cast<Eigen::Index>(n) + 7) & ~Eigen::Index{7};
  const auto run = [&](double* work) {
    student_t_summed(y, nu, mu, sigma, mask, propto, o, work, stride);
  };
  if (n <= static_cast<std::size_t>(kStack)) {
    alignas(64) double work[5 * kStack];
    run(work);
  } else {
    run(aligned_tls_work(static_cast<std::size_t>(5 * stride)));
  }
}

void student_t_lpdf_run(KernelCtx& ctx) {
  count_call();
  const DensityMode mode = density_mode(ctx);
  const bool propto = mode.propto;
  const unsigned mask = mode.active;
  if (mode.elementwise) {
    const int64_t N = ctx.out.len;
    for (int64_t n = 0; n < N; ++n) {
      Out4 o;
      for (int k = 0; k < 4; ++k) {
        o.buf[k] = ctx.scratch + static_cast<int64_t>(k) * N + n;
        o.len[k] = 1;
      }
      o.connected = ctx.scratch + 4 * N + n;
      o.value = ctx.out.data + n;
      student_t_dispatch(ctx.in[0].data[ctx.in[0].len == 1 ? 0 : n],
                         ctx.in[1].data[ctx.in[1].len == 1 ? 0 : n],
                         ctx.in[2].data[ctx.in[2].len == 1 ? 0 : n],
                         ctx.in[3].data[ctx.in[3].len == 1 ? 0 : n], mask,
                         propto, o, 1);
    }
    return;
  }
  Out4 o;
  int64_t off = 0;
  std::size_t n = 1;
  for (int k = 0; k < 4; ++k) {
    o.buf[k] = ctx.scratch + off;
    o.len[k] = ctx.in[k].len;
    off += ctx.in[k].len;
    n = std::max<std::size_t>(n, static_cast<std::size_t>(ctx.in[k].len));
  }
  o.connected = ctx.scratch + off;
  o.value = ctx.out.data;
  with_view(ctx.in[0], [&](const auto& y) {
    with_view(ctx.in[1], [&](const auto& nu) {
      with_view(ctx.in[2], [&](const auto& mu) {
        with_view(ctx.in[3], [&](const auto& sigma) {
          student_t_dispatch(y, nu, mu, sigma, mask, propto, o, n);
        });
      });
    });
  });
}

template <int Arrays, typename F>
void with_work(std::size_t n, F&& f) {
  constexpr Eigen::Index kStack = 512;
  const Eigen::Index stride =
      (static_cast<Eigen::Index>(n) + 7) & ~Eigen::Index{7};
  if (n <= static_cast<std::size_t>(kStack)) {
    alignas(64) double work[Arrays * kStack];
    f(work, stride);
  } else {
    f(aligned_tls_work(static_cast<std::size_t>(Arrays * stride)), stride);
  }
}

struct NormalOp {
  template <typename Y, typename M, typename S>
  static void run(const Y& y, const M& mu, const S& sigma, unsigned mask,
                  bool propto, const Out& o) {
    with_work<1>(max_size_of(y, mu, sigma), [&](double* work, Eigen::Index) {
      normal_summed(y, mu, sigma, mask, propto, o, work);
    });
  }
};

struct CauchyOp {
  template <typename Y, typename M, typename S>
  static void run(const Y& y, const M& mu, const S& sigma, unsigned mask,
                  bool propto, const Out& o) {
    with_work<1>(max_size_of(y, mu, sigma), [&](double* work, Eigen::Index) {
      cauchy_summed(y, mu, sigma, mask, propto, o, work);
    });
  }
};

struct LognormalOp {
  template <typename Y, typename M, typename S>
  static void run(const Y& y, const M& mu, const S& sigma, unsigned mask,
                  bool propto, const Out& o) {
    with_work<4>(
        max_size_of(y, mu, sigma), [&](double* work, Eigen::Index stride) {
          lognormal_summed(y, mu, sigma, mask, propto, o, work, stride);
        });
  }
};

struct BetaOp {
  template <typename Y, typename A, typename B>
  static void run(const Y& y, const A& alpha, const B& beta, unsigned mask,
                  bool propto, const Out& o) {
    with_work<4>(max_size_of(y, alpha, beta),
                 [&](double* work, Eigen::Index stride) {
                   beta_summed(y, alpha, beta, mask, propto, o, work, stride);
                 });
  }
};

struct GammaOp {
  template <typename Y, typename A, typename B>
  static void run(const Y& y, const A& alpha, const B& beta, unsigned mask,
                  bool propto, const Out& o) {
    with_work<3>(max_size_of(y, alpha, beta),
                 [&](double* work, Eigen::Index stride) {
                   gamma_summed(y, alpha, beta, mask, propto, o, work, stride);
                 });
  }
};

// normal_lpdf over a tile of elementwise calls whose arguments all pass the
// checks. Each lane computes what normal_summed computes for one element,
// in the same order, so the bits agree. A shared scale is inverted and its
// log taken once. Returns false, having written nothing, when a lane would
// take another path; the caller then runs the lanes one at a time.
bool normal_tile(KernelCtx& ctx, unsigned mask, bool propto) {
  if (mask == 0) return false;
  const int64_t N = ctx.out.len;
  const double* y = ctx.in[0].data;
  const double* mu = ctx.in[1].data;
  const double* sigma = ctx.in[2].data;
  const int64_t ys = ctx.in[0].len == 1 ? 0 : 1;
  const int64_t ms = ctx.in[1].len == 1 ? 0 : 1;
  const bool shared_sigma = ctx.in[2].len == 1;
  bool clear = true;
  for (int64_t n = 0; n < N; ++n) {
    const double s = sigma[shared_sigma ? 0 : n];
    clear &= std::isfinite(y[n * ys]) & std::isfinite(mu[n * ms]) &
             std::isfinite(s) & (s > 0);
  }
  if (!clear) return false;
  const bool ya = (mask & 1u) != 0, ma = (mask & 2u) != 0,
             sa = (mask & 4u) != 0;
  const bool log_term = !propto || sa;
  double* const dy = ctx.scratch;
  double* const dmu = ctx.scratch + N;
  double* const dsigma = ctx.scratch + 2 * N;
  double* const connected = ctx.scratch + 3 * N;
  const double one = static_cast<double>(std::size_t{1});
  const double constant = stan::math::NEG_LOG_SQRT_TWO_PI * one;
  const double shared_inv = shared_sigma ? 1.0 / sigma[0] : 0.0;
  const double shared_log =
      shared_sigma && log_term ? std::log(sigma[0]) * one / one : 0.0;
  for (int64_t n = 0; n < N; ++n) {
    const double inv_sigma = shared_sigma ? shared_inv : 1.0 / sigma[n];
    const double y_scaled = (y[n * ys] - mu[n * ms]) * inv_sigma;
    const double y_scaled_sq = y_scaled * y_scaled;
    double logp = -0.5 * y_scaled_sq;
    if (!propto) logp += constant;
    if (log_term)
      logp -= shared_sigma ? shared_log : std::log(sigma[n]) * one / one;
    const double scaled_diff = inv_sigma * y_scaled;
    if (ya) dy[n] = -scaled_diff;
    if (sa) dsigma[n] = inv_sigma * y_scaled_sq - inv_sigma;
    if (ma) dmu[n] = scaled_diff;
    ctx.out.data[n] = logp;
    connected[n] = 1.0;
  }
  g_batched_lanes += static_cast<std::size_t>(N);
  return true;
}

// The elementwise form, out of line so that the summed form's code is the
// same as before the batched tile was added.
template <typename Op>
[[gnu::noinline]] void fused_lpdf_elementwise(KernelCtx& ctx, unsigned mask,
                                              bool propto) {
  if constexpr (std::is_same_v<Op, NormalOp>)
    if (normal_tile(ctx, mask, propto)) return;
  const int64_t N = ctx.out.len;
  for (int64_t n = 0; n < N; ++n) {
    Out o;
    for (int k = 0; k < 3; ++k) {
      o.buf[k] = ctx.scratch + static_cast<int64_t>(k) * N + n;
      o.len[k] = 1;
    }
    o.connected = ctx.scratch + 3 * N + n;
    o.value = ctx.out.data + n;
    Op::run(ctx.in[0].data[ctx.in[0].len == 1 ? 0 : n],
            ctx.in[1].data[ctx.in[1].len == 1 ? 0 : n],
            ctx.in[2].data[ctx.in[2].len == 1 ? 0 : n], mask, propto, o);
  }
}

template <typename Op>
void fused_lpdf(KernelCtx& ctx) {
  count_call();
  const DensityMode mode = density_mode(ctx);
  const bool propto = mode.propto;
  const unsigned mask = mode.active;
  if (mode.elementwise) {
    fused_lpdf_elementwise<Op>(ctx, mask, propto);
    return;
  }
  Out o;
  int64_t off = 0;
  for (int k = 0; k < 3; ++k) {
    o.buf[k] = ctx.scratch + off;
    o.len[k] = ctx.in[k].len;
    off += ctx.in[k].len;
  }
  o.connected = ctx.scratch + off;
  o.value = ctx.out.data;
  with_view(ctx.in[0], [&](const auto& y) {
    with_view(ctx.in[1], [&](const auto& mu) {
      with_view(ctx.in[2], [&](const auto& sigma) {
        Op::run(y, mu, sigma, mask, propto, o);
      });
    });
  });
}

}  // namespace

#ifdef STANLI_FUSED_ONLY
namespace {
struct OracleSwitchNotice {
  OracleSwitchNotice() {
    const char* e = std::getenv("STANLI_NO_FUSED_DENSITY");
    if (e != nullptr && e[0] != '\0' && e[0] != '0')
      std::fputs(
          "stanli: STANLI_NO_FUSED_DENSITY is ignored: this build does not "
          "contain Stan Math's kernels for the fused densities (CMake option "
          "STANLI_STAN_DENSITY_ORACLE=OFF)\n",
          stderr);
  }
} g_oracle_switch_notice;
}  // namespace
#endif

#ifndef STANLI_FUSED_ONLY
bool fused_density_enabled() {
  int v = g_enabled.load(std::memory_order_relaxed);
  if (v < 0) {
    const char* e = std::getenv("STANLI_NO_FUSED_DENSITY");
    v = !(e != nullptr && e[0] != '\0' && e[0] != '0');
    g_enabled.store(v, std::memory_order_relaxed);
  }
  return v != 0;
}

void set_fused_density(bool on) {
  g_enabled.store(on ? 1 : 0, std::memory_order_relaxed);
}

std::size_t fused_density_calls() { return g_calls; }
#endif

std::size_t fused_density_batched_lanes() { return g_batched_lanes; }

void ordered_logistic_lpmf_fused(KernelCtx& ctx, int64_t n) {
  count_call();
  static constexpr const char* function = "ordered_logistic";
  const int* y = ctx.idata;
  const int64_t L = ctx.in[0].len, C = ctx.in[1].len;
  const double* lambda = ctx.in[0].data;
  const double* cut = ctx.in[1].data;
  OrderedOut o{ctx.scratch,         L,           ctx.scratch + L, C,
               ctx.scratch + L + C, ctx.out.data};
  const bool scalar_lambda = L == 1;
  const Eigen::Map<const Eigen::ArrayXd> lambda_vec(lambda, L);
  const auto yvec = [&] { return std::vector<int>(y, y + n); };
  const auto cut_vec = [&] {
    return Eigen::Map<const Eigen::VectorXd>(cut, C);
  };
  const auto check_lambda = [&] {
    if (scalar_lambda)
      stan::math::check_finite(function, "Location parameter", lambda[0]);
    else
      stan::math::check_finite(function, "Location parameter", lambda_vec);
  };
  if (!scalar_lambda && n != L)
    stan::math::check_consistent_sizes(function, "Integers", yvec(),
                                       "Locations", lambda_vec);
  const bool lambda_ok =
      scalar_lambda ? std::isfinite(lambda[0]) : lambda_vec.isFinite().all();
  if (!lambda_ok) check_lambda();
  if (L == 0) {
    zero_ordered(o);
    return;
  }
  const int K = static_cast<int>(C) + 1;
  bool y_ok = true;
  for (int64_t i = 0; i < n; ++i) y_ok = y_ok && y[i] >= 1 && y[i] <= K;
  if (!y_ok)
    stan::math::check_bounded(function, "Random variable", yvec(), 1, K);
  bool cuts_ok = true;
  for (int64_t i = 1; i < C; ++i) cuts_ok = cuts_ok && cut[i] > cut[i - 1];
  if (C >= 1) cuts_ok = cuts_ok && std::isfinite(cut[0]);
  if (C >= 2) cuts_ok = cuts_ok && std::isfinite(cut[C - 1]);
  if (!cuts_ok) {
    stan::math::check_ordered(function, "Cut-points", cut_vec());
    if (K > 1) {
      if (K > 2)
        stan::math::check_finite(function, "Final cut-point", cut[K - 2]);
      stan::math::check_finite(function, "First cut-point", cut[0]);
    }
  }
  if (n != (scalar_lambda ? 1 : L))
    stan::math::check_size_match(function, "Integers", n, "Locations", L);
  const Eigen::Index N = scalar_lambda ? 1 : static_cast<Eigen::Index>(L);
  constexpr Eigen::Index kStack = 512;
  const Eigen::Index stride = (N + 7) & ~Eigen::Index{7};
  const auto run = [&](const auto& lambda_val) {
    if (N <= kStack) {
      alignas(64) double work[11 * kStack];
      ordered_logistic_summed(lambda_val, y, N, K, cut, work, o);
    } else {
      ordered_logistic_summed(
          lambda_val, y, N, K, cut,
          aligned_tls_work(static_cast<std::size_t>(11 * stride)), o);
    }
  };
  if (scalar_lambda)
    run(lambda[0]);
  else
    run(lambda_vec);
}

void normal_lpdf_fused(KernelCtx& ctx) { fused_lpdf<NormalOp>(ctx); }
void cauchy_lpdf_fused(KernelCtx& ctx) { fused_lpdf<CauchyOp>(ctx); }
void student_t_lpdf_fused(KernelCtx& ctx) { student_t_lpdf_run(ctx); }
void lognormal_lpdf_fused(KernelCtx& ctx) { fused_lpdf<LognormalOp>(ctx); }
void beta_lpdf_fused(KernelCtx& ctx) { fused_lpdf<BetaOp>(ctx); }
void gamma_lpdf_fused(KernelCtx& ctx) { fused_lpdf<GammaOp>(ctx); }

}  // namespace dens
}  // namespace stanli
