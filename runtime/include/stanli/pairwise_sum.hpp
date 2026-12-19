// Long sums that stay accurate to a few ULP.
//
// When a pass merges a loop of scalar calls into one vector call, one kernel
// adds thousands of terms into one value. A plain running sum then loses up
// to about n/2 ULP, and is often less accurate than CmdStan, which adds the
// same terms one call at a time. A pairwise sum splits the range in halves,
// so its error grows with log2(n) instead of n.
//
// Up to kPairwiseBlock terms are added one at a time, in the order that the
// kernel always used. That keeps short sums bit for bit equal to the scalar
// operations and Stan Math calls that they replace.
#ifndef STANLI_PAIRWISE_SUM_HPP
#define STANLI_PAIRWISE_SUM_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/stanli_jit.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace stanli {

inline constexpr int64_t kPairwiseBlock = 8;

// An autodiff sum() or mean() of up to kPlainSumMax terms adds in order,
// as Stan Math does; a longer one is compensated (compensated_sum). A
// compensated sum costs about seven operations per term, so the cutoff gives
// up its accuracy on sums of up to 32 terms for speed. Measured on arm64,
// 181 independent sums of 32 terms take 4.4 ns each plain and 10.1 ns
// compensated, and a model that adds 181 sums of 11 terms had a 1.14x
// slower gradient with the cutoff at 8. A sum without autodiff is
// compensated at any length (SumGrouping::Compensated).
inline constexpr int64_t kPlainSumMax = 32;

// The sum that pairwise_sum forms when log2(Blocks) halvings, and no fewer,
// split every part of the range down to kPairwiseBlock terms or fewer. Each
// of the Blocks blocks then has m or m + 1 terms. The blocks are added side
// by side rather than one after another, so that the processor can overlap
// their additions, and no call separates them.
template <int Blocks, typename Term>
[[gnu::always_inline]] inline double pairwise_blocks(int64_t begin, int64_t end,
                                                     const Term& term) {
  int64_t start[Blocks + 1];
  start[0] = begin;
  start[Blocks] = end;
  for (int step = Blocks; step > 1; step /= 2) {
    for (int j = 0; j < Blocks; j += step)
      start[j + step / 2] = start[j] + (start[j + step] - start[j]) / 2;
  }
  const int64_t m = (end - begin) / Blocks;
  double sum[Blocks] = {};
  for (int64_t t = 0; t < m; ++t) {
    for (int j = 0; j < Blocks; ++j) sum[j] += term(start[j] + t);
  }
  for (int j = 0; j < Blocks; ++j)
    if (start[j] + m < start[j + 1]) sum[j] += term(start[j] + m);
  for (int width = Blocks; width > 1; width /= 2) {
    for (int j = 0; j < width / 2; ++j) sum[j] = sum[2 * j] + sum[2 * j + 1];
  }
  return sum[0];
}

// term(begin) + ... + term(end - 1): blocks of up to kPairwiseBlock terms in
// order, and the blocks pairwise.
template <typename Term>
double pairwise_sum(int64_t begin, int64_t end, const Term& term) {
  const int64_t n = end - begin;
  if (n <= kPairwiseBlock) {
    double sum = 0.0;
    for (int64_t i = begin; i < end; ++i) sum += term(i);
    return sum;
  }
  // The halving reaches its blocks at one level for every n up to
  // 8 * kPairwiseBlock except 17 and 33 to 35, which the recursion handles.
  if (n <= 2 * kPairwiseBlock) return pairwise_blocks<2>(begin, end, term);
  if (n <= 4 * kPairwiseBlock && n / 2 > kPairwiseBlock)
    return pairwise_blocks<4>(begin, end, term);
  if (n <= 8 * kPairwiseBlock && n / 4 > kPairwiseBlock)
    return pairwise_blocks<8>(begin, end, term);
  const int64_t mid = begin + n / 2;
  return pairwise_sum(begin, mid, term) + pairwise_sum(mid, end, term);
}

inline double pairwise_sum(const double* x, int64_t n) {
  return pairwise_sum(0, n, [x](int64_t i) { return x[i]; });
}

// Knuth's two-sum: the exact rounding error of s = fl(a + b), without
// Neumaier's comparison. Every compensated sum here is built on it.
[[gnu::always_inline]] inline double two_sum_error(double a, double b,
                                                   double s) {
  const double b_part = s - a;
  return (a - (s - b_part)) + (b - b_part);
}

// two_sum_error for a finite s. Near the top of the range, s - a can
// overflow although s is finite (a = -0x1.8p971, b = DBL_MAX), and the
// error comes out NaN. The halves of a, b and s are exact there and their
// error is exactly half, so the cold path recomputes it from them, as
// block_math_prim.hpp and the JIT helpers do.
[[gnu::always_inline]] inline double two_sum_error_safe(double a, double b,
                                                        double s) {
  const double err = two_sum_error(a, b, s);
  if (!std::isfinite(err)) [[unlikely]]
    return 2.0 * two_sum_error(0.5 * a, 0.5 * b, 0.5 * s);
  return err;
}

// sum = fl(sum + b), and error += the exact rounding error. No branch, so
// that lanes of these vectorize: near overflow, `error` can become NaN even
// though `sum` stays finite. A caller checks the result after its loop and
// adds the terms again with two_sum_finite_into when it is not finite.
[[gnu::always_inline]] inline void two_sum_into(double& sum, double b,
                                                double& error) {
  const double next = sum + b;
  error += two_sum_error(sum, b, next);
  sum = next;
}

// Same as two_sum_into, keeping `error` finite: exact when `sum + b` is
// finite (two_sum_error_safe), and unchanged when `sum + b` overflows to
// +-inf or becomes NaN, so that a later `sum + error` preserves +-inf.
[[gnu::always_inline]] inline void two_sum_finite_into(double& sum, double b,
                                                       double& error) {
  const double next = sum + b;
  if (std::isfinite(next)) error += two_sum_error_safe(sum, b, next);
  sum = next;
}

// The total of four lanes of a compensated sum and their errors, added
// pairwise; an infinite or NaN total comes back without its correction.
inline double combine_lanes(double (&sum)[4], double (&error)[4]) {
  for (int width = 4; width > 1; width /= 2) {
    for (int j = 0; j < width / 2; ++j) {
      const double s = sum[2 * j] + sum[2 * j + 1];
      const double e = std::isfinite(s)
                           ? two_sum_error_safe(sum[2 * j], sum[2 * j + 1], s)
                           : 0.0;
      sum[j] = s;
      error[j] = error[2 * j] + error[2 * j + 1] + e;
    }
  }
  return std::isfinite(sum[0]) ? sum[0] + error[0] : sum[0];
}

// x[0] + ... + x[n - 1] compensated one term at a time, in order, with
// two_sum_finite_into. The four-lane sums below fall back to this when
// their result is not finite: a lane can overflow on terms whose sum is
// finite ({1e308, -1e308, 1e308, -1e308, ...} puts 1e308 twice in lanes 0
// and 2), and a lane's error can become NaN near overflow. Terms whose sum
// overflows, and NaN terms, give what a plain sum gives here too.
[[gnu::cold, gnu::noinline]] inline double compensated_sum_in_order(
    const double* x, int64_t n) {
  double sum = 0.0, error = 0.0;
  for (int64_t i = 0; i < n; ++i) two_sum_finite_into(sum, x[i], error);
  return std::isfinite(sum) ? sum + error : sum;
}

// x[0] + ... + x[n - 1] with Neumaier's compensation, which keeps the exact
// rounding error of every addition and adds the errors at the end. Knuth's
// two-sum finds each error without Neumaier's comparison. Four lanes each
// take every fourth term, and the lanes and their errors are combined the
// same way at the end; written out, the lanes vectorize and the result does
// not depend on the vector width. The result is within about
// eps * |sum| + (n * eps)^2 * sum(|x|) of the exact sum (Ogita, Rump and
// Oishi's Sum2): close to correctly rounded unless the terms cancel to
// almost nothing. An infinite or NaN total is returned without its
// correction, which would be NaN, so non-finite terms give what a plain sum
// gives. When the lanes give a result that is not finite, the terms are
// added again in order (compensated_sum_in_order): only then is the loop
// not branch-free.
inline double compensated_sum(const double* x, int64_t n) {
  constexpr int kLanes = 4;
  double sum[kLanes] = {}, error[kLanes] = {};
  int64_t i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (int j = 0; j < kLanes; ++j) two_sum_into(sum[j], x[i + j], error[j]);
  }
  for (int j = 0; i < n; ++i, ++j) two_sum_into(sum[j], x[i], error[j]);
  const double r = combine_lanes(sum, error);
  if (std::isfinite(r)) [[likely]]
    return r;
  return compensated_sum_in_order(x, n);
}

// compensated_sum for terms that arrive one at a time: result() equals
// compensated_sum of the terms passed to add(), in that order, bit for bit.
// Term i goes to lane i % 4, as it does there. It cannot add the terms
// again, so it also keeps the in-order sum that compensated_sum falls back
// to.
class CompensatedSum {
 public:
  void add(double x) {
    const int j = static_cast<int>(n_ & 3);
    two_sum_into(sum_[j], x, error_[j]);
    two_sum_finite_into(in_order_, x, in_order_error_);
    ++n_;
  }
  int64_t count() const { return n_; }
  double result() const {
    double sum[4] = {sum_[0], sum_[1], sum_[2], sum_[3]};
    double error[4] = {error_[0], error_[1], error_[2], error_[3]};
    const double r = combine_lanes(sum, error);
    if (std::isfinite(r)) return r;
    return std::isfinite(in_order_) ? in_order_ + in_order_error_ : in_order_;
  }

 private:
  double sum_[4] = {};
  double error_[4] = {};
  double in_order_ = 0.0;
  double in_order_error_ = 0.0;
  int64_t n_ = 0;
};

// x[0] + ... + x[n - 1] in order with Knuth's two-sum, adding the rounding
// errors at the end: compensated_sum's accuracy for a short sum, with one
// dependent addition per term. [1e16, 1, -1e16, 1] sums to 2, where a plain
// sum gives 1. Falls back to compensated_sum_in_order on non-finite results
// so intermediate overflow near DBL_MAX recovers identically to
// compensated_sum.
inline double compensated_sum_short(const double* x, int64_t n) {
  double sum = 0.0, error = 0.0;
  for (int64_t i = 0; i < n; ++i) two_sum_into(sum, x[i], error);
  const double r = std::isfinite(sum) ? sum + error : sum;
  if (std::isfinite(r)) [[likely]]
    return r;
  return compensated_sum_in_order(x, n);
}

// The sum of x[0, n) with a SumGrouping: a Pairwise sum is pairwise at any
// length; an InOrder sum adds in order up to kPlainSumMax terms and is
// compensated beyond; a Compensated sum is compensated at any length, in
// order up to kPlainSumMax terms and in four lanes beyond.
inline double sum_grouped(const double* x, int64_t n, SumGrouping grouping) {
  if (n == 0) return 0.0;
  if (grouping == SumGrouping::Pairwise) return pairwise_sum(x, n);
  if (n > kPlainSumMax) return compensated_sum(x, n);
  if (grouping == SumGrouping::Compensated) return compensated_sum_short(x, n);
  double sum = 0.0;
  for (int64_t i = 0; i < n; ++i) sum += x[i];
  return sum;
}

// acc += term(0) + ... + term(n - 1). A short sum goes into acc one term at a
// time; a longer one is summed pairwise and added once.
template <typename Term>
void add_sum(double& acc, int64_t n, const Term& term) {
  if (n <= kPairwiseBlock) {
    for (int64_t i = 0; i < n; ++i) acc += term(i);
    return;
  }
  acc += pairwise_sum(0, n, term);
}

// The cold end of the lane scatters: for each slot s that bad[s] marks,
// (slots[s], comp[s]) takes the values for s again, in order, with
// two_sum_finite_into. One pass over the values serves every marked slot.
template <typename Slot, typename Value>
[[gnu::cold, gnu::noinline]] void scatter_replay_in_order(
    double* slots, double* comp, const uint8_t* bad, int64_t n,
    const Slot& slot, const Value& value) {
  for (int64_t k = 0; k < n; ++k) {
    const auto s = static_cast<int64_t>(slot(k));
    if (bad[s]) two_sum_finite_into(slots[s], value(k), comp[s]);
  }
}

inline constexpr int kScatterLanes = 4;
// Up to this many slots, scatter_add_dense keeps four lanes per slot; their
// sums and errors then take 32 KiB.
inline constexpr int64_t kScatterLaneSlotsMax = 512;

// scatter_add when every slot receives kScatterLanes values on average or
// more, by Knuth's two-sum into a sum and an error per slot. With few slots
// the same slot comes back within a few values, and each addition would wait
// for the previous one through memory, so value k goes to lane k % 4, each
// lane keeps its own sum and error for every slot. At the end each slot adds
// its lanes and all their errors; a slot whose total is then not finite
// adds its values again in order (as compensated_sum does). With more
// slots, one lane adds into the slots in place, in order. Runs of values for
// one slot stay in registers and still apply Knuth's two-sum to every term
// so cancellation within a run is never lost.
template <typename Slot, typename Value>
void scatter_add_dense(double* slots, int64_t n_slots, int64_t n,
                       const Slot& slot, const Value& value,
                       ScratchArena* scratch = nullptr) {
  ScratchMark mark(scratch);
  if (n_slots > kScatterLaneSlotsMax) {
    const auto size = static_cast<size_t>(n_slots);
    double* error = mark.alloc_zero<double>(size);
    int64_t k = 0;
    while (k < n) {
      const auto s = static_cast<int64_t>(slot(k));
      const int64_t run_start = k;
      const double sv0 = slots[s], se0 = error[s];
      double sv = sv0, se = se0;
      do {
        two_sum_into(sv, value(k), se);
      } while (++k < n && static_cast<int64_t>(slot(k)) == s);
      if (!std::isfinite(sv) || !std::isfinite(se)) [[unlikely]] {
        sv = sv0;
        se = se0;
        for (int64_t i = run_start; i < k; ++i)
          two_sum_finite_into(sv, value(i), se);
      }
      slots[s] = sv;
      error[s] = se;
    }
    for (int64_t s = 0; s < n_slots; ++s)
      if (std::isfinite(slots[s])) slots[s] += error[s];
    return;
  }
  constexpr int L = kScatterLanes;
  const auto size = static_cast<size_t>(2 * L * n_slots);
  double* sum = mark.alloc_zero<double>(size);
  double* error = sum + L * n_slots;
  int64_t k = 0;
  while (k + L <= n) {
    int64_t s[L];
    for (int l = 0; l < L; ++l) s[l] = static_cast<int64_t>(slot(k + l));
    if (s[0] == s[1] && s[0] == s[2] && s[0] == s[3]) {
      const int64_t run = s[0];
      double c[L] = {}, e[L] = {};
      do {
        for (int l = 0; l < L; ++l) two_sum_into(c[l], value(k + l), e[l]);
        k += L;
      } while (k + L <= n && static_cast<int64_t>(slot(k)) == run &&
               static_cast<int64_t>(slot(k + 1)) == run &&
               static_cast<int64_t>(slot(k + 2)) == run &&
               static_cast<int64_t>(slot(k + 3)) == run);
      for (int l = 0; l < L; ++l) {
        two_sum_into(sum[l * n_slots + run], c[l], error[l * n_slots + run]);
        error[l * n_slots + run] += e[l];
      }
      continue;
    }
    for (int l = 0; l < L; ++l)
      two_sum_into(sum[l * n_slots + s[l]], value(k + l),
                   error[l * n_slots + s[l]]);
    k += L;
  }
  for (; k < n; ++k) {
    const auto s = static_cast<int64_t>(slot(k));
    two_sum_into(sum[s], value(k), error[s]);
  }
  uint8_t* bad = nullptr;
  for (int64_t s = 0; s < n_slots; ++s) {
    double total = slots[s], e = 0.0;
    for (int l = 0; l < L; ++l) {
      two_sum_finite_into(total, sum[l * n_slots + s], e);
      e += error[l * n_slots + s];
    }
    const double r = std::isfinite(total) ? total + e : total;
    if (std::isfinite(r)) [[likely]] {
      slots[s] = r;
      continue;
    }
    // A lane overflowed on values that cancel, or a lane's error is NaN:
    // this slot takes its values again, in order. Lane 0's error for s is
    // spent, so it holds the slot's in-order error from here on.
    if (bad == nullptr)
      bad = mark.alloc_zero<uint8_t>(static_cast<size_t>(n_slots));
    bad[s] = 1;
    error[s] = 0.0;
  }
  if (bad == nullptr) return;
  scatter_replay_in_order(slots, error, bad, n, slot, value);
  for (int64_t s = 0; s < n_slots; ++s)
    if (bad[s] && std::isfinite(slots[s])) slots[s] += error[s];
}

// Persistent-compensation scatter: accumulates `value(k)` into the caller's
// `(slots[slot(k)], comp[slot(k)])` compensated pairs without flushing `comp`
// into `slots`. Preserves exact cancellation across multiple tiled/tail
// scatter calls that target the same adjoint cell.
template <typename Slot, typename Value>
void scatter_add_comp(double* slots, double* comp, int64_t n_slots, int64_t n,
                      const Slot& slot, const Value& value,
                      ScratchArena* scratch = nullptr) {
  if (n <= 0 || n_slots <= 0) return;
  constexpr int L = kScatterLanes;
  // Run-structured indices (e.g. sorted group/doc ids, regardless of n_slots):
  // accumulate each contiguous run in registers (4 independent compensated
  // lanes for runs >= 4) and fold directly into (slots[run], comp[run]),
  // avoiding both store-to-load stalls and per-tile buffer zero/flush.
  if (n >= 2 &&
      (static_cast<int64_t>(slot(0)) == static_cast<int64_t>(slot(1)) ||
       (n >= 4 &&
        (static_cast<int64_t>(slot(1)) == static_cast<int64_t>(slot(2)) ||
         static_cast<int64_t>(slot(2)) == static_cast<int64_t>(slot(3)))))) {
    int64_t k = 0;
    while (k < n) {
      const auto run = static_cast<int64_t>(slot(k));
      if (k + L <= n && static_cast<int64_t>(slot(k + 1)) == run &&
          static_cast<int64_t>(slot(k + 2)) == run &&
          static_cast<int64_t>(slot(k + 3)) == run) {
        const int64_t run_start = k;
        double c[L] = {}, e[L] = {};
        do {
          for (int l = 0; l < L; ++l) two_sum_into(c[l], value(k + l), e[l]);
          k += L;
        } while (k + L <= n && static_cast<int64_t>(slot(k)) == run &&
                 static_cast<int64_t>(slot(k + 1)) == run &&
                 static_cast<int64_t>(slot(k + 2)) == run &&
                 static_cast<int64_t>(slot(k + 3)) == run);
        double sv = slots[run], ce = comp[run];
        double sv_try = sv, ce_try = ce;
        bool lane_finite = true;
        for (int l = 0; l < L; ++l) {
          // A lane's error is NaN when its two-sum overflowed on a finite
          // sum; the replay below recovers it.
          if (!std::isfinite(c[l]) || !std::isfinite(e[l])) {
            lane_finite = false;
            break;
          }
          two_sum_finite_into(sv_try, c[l], ce_try);
          ce_try += e[l];
          if (!std::isfinite(sv_try) || !std::isfinite(ce_try)) {
            lane_finite = false;
            break;
          }
        }
        if (lane_finite) {
          while (k < n && static_cast<int64_t>(slot(k)) == run) {
            two_sum_into(sv_try, value(k), ce_try);
            ++k;
          }
          if (!std::isfinite(sv_try) || !std::isfinite(ce_try)) [[unlikely]]
            lane_finite = false;
        } else {
          while (k < n && static_cast<int64_t>(slot(k)) == run) ++k;
        }
        if (lane_finite) {
          sv = sv_try;
          ce = ce_try;
        } else {
          // Strided 4-lane grouping can overflow cancelling runs (either in
          // the 4-lane prefix or at the scalar tail); replay the full run
          // sequentially in original order.
          for (int64_t i = run_start; i < k; ++i)
            two_sum_finite_into(sv, value(i), ce);
        }
        slots[run] = sv;
        comp[run] = ce;
      } else {
        const int64_t run_start = k;
        const double sv0 = slots[run], ce0 = comp[run];
        double sv = sv0, ce = ce0;
        do {
          two_sum_into(sv, value(k), ce);
        } while (++k < n && static_cast<int64_t>(slot(k)) == run);
        if (!std::isfinite(sv) || !std::isfinite(ce)) [[unlikely]] {
          sv = sv0;
          ce = ce0;
          for (int64_t i = run_start; i < k; ++i)
            two_sum_finite_into(sv, value(i), ce);
        }
        slots[run] = sv;
        comp[run] = ce;
      }
    }
    return;
  }
  if (n >= kScatterLanes * n_slots && n_slots <= kScatterLaneSlotsMax) {
    ScratchMark mark(scratch);
    const auto size = static_cast<size_t>(2 * L * n_slots);
    double* sum = mark.alloc_zero<double>(size);
    double* error = sum + L * n_slots;
    int64_t k = 0;
    while (k + L <= n) {
      int64_t s[L];
      for (int l = 0; l < L; ++l) s[l] = static_cast<int64_t>(slot(k + l));
      if (s[0] == s[1] && s[0] == s[2] && s[0] == s[3]) {
        const int64_t run = s[0];
        double c[L] = {}, e[L] = {};
        do {
          for (int l = 0; l < L; ++l) two_sum_into(c[l], value(k + l), e[l]);
          k += L;
        } while (k + L <= n && static_cast<int64_t>(slot(k)) == run &&
                 static_cast<int64_t>(slot(k + 1)) == run &&
                 static_cast<int64_t>(slot(k + 2)) == run &&
                 static_cast<int64_t>(slot(k + 3)) == run);
        for (int l = 0; l < L; ++l) {
          two_sum_finite_into(sum[l * n_slots + run], c[l],
                              error[l * n_slots + run]);
          if (std::isfinite(c[l]) && std::isfinite(sum[l * n_slots + run]))
            error[l * n_slots + run] += e[l];
        }
        continue;
      }
      for (int l = 0; l < L; ++l)
        two_sum_into(sum[l * n_slots + s[l]], value(k + l),
                     error[l * n_slots + s[l]]);
      k += L;
    }
    for (; k < n; ++k) {
      const auto s = static_cast<int64_t>(slot(k));
      two_sum_into(sum[s], value(k), error[s]);
    }
    uint8_t* bad = nullptr;
    for (int64_t s = 0; s < n_slots; ++s) {
      double total = slots[s], e = comp[s];
      bool ok = true;
      for (int l = 0; l < L; ++l) {
        if (!std::isfinite(sum[l * n_slots + s]) ||
            !std::isfinite(error[l * n_slots + s])) {
          ok = false;
          break;
        }
        two_sum_finite_into(total, sum[l * n_slots + s], e);
        e += error[l * n_slots + s];
        if (!std::isfinite(total) || !std::isfinite(e)) {
          ok = false;
          break;
        }
      }
      if (ok) {
        slots[s] = total;
        comp[s] = e;
      } else {
        // The slot takes its values again, in order, from where it was.
        if (bad == nullptr)
          bad = mark.alloc_zero<uint8_t>(static_cast<size_t>(n_slots));
        bad[s] = 1;
      }
    }
    if (bad != nullptr)
      scatter_replay_in_order(slots, comp, bad, n, slot, value);
    return;
  }
  // Sparse / many-slot path: single load of slot(k) per element and branchless
  // finite-error select so random-index gathers (like LDA) avoid mispredicted
  // run-detection and finite-check branches.
  for (int64_t k = 0; k < n; ++k) {
    const auto s = static_cast<int64_t>(slot(k));
    const double sv = slots[s];
    const double b = value(k);
    const double next = sv + b;
    const double err = two_sum_error_safe(sv, b, next);
    slots[s] = next;
    const double ce = comp[s];
    comp[s] = std::isfinite(next) ? ce + err : ce;
  }
}

// slots[slot(k)] += value(k) for k in [0, n). The sum for each slot is
// compensated, so that a slot that receives thousands of values stays within
// a few ULP of their exact sum. When the values are few for the number of
// slots, grouping them by slot would cost time in proportion to the number
// of slots on every call, so a slot keeps the rounding error of its running
// sum by Neumaier's rule instead, and the error is added at the end to a
// slot that received more than kPairwiseBlock values. A slot that received
// fewer ends on the plain running sum. slot(k) must lie in [0, n_slots).
template <typename Slot, typename Value>
void scatter_add(double* slots, int64_t n_slots, int64_t n, const Slot& slot,
                 const Value& value, ScratchArena* scratch = nullptr) {
  if (n <= kPairwiseBlock) {  // no slot can receive a long sum
    for (int64_t k = 0; k < n; ++k) slots[slot(k)] += value(k);
    return;
  }
  if (n >= kScatterLanes * n_slots) {
    scatter_add_dense(slots, n_slots, n, slot, value, scratch);
    return;
  }
  using Correction = ScratchArena::ScatterCorrection;
  ScratchMark mark(scratch);
  Correction* corrections = nullptr;
  size_t* touched = nullptr;
  size_t n_touched = 0;
  const bool use_reusable = scratch != nullptr && !scratch->scatter_in_use();
  if (use_reusable) {
    corrections =
        scratch->scatter_corrections(static_cast<size_t>(n_slots)).data();
    touched = mark.alloc<size_t>(static_cast<size_t>(n));
    scratch->set_scatter_in_use(true);
  } else {
    corrections = mark.alloc_zero<Correction>(static_cast<size_t>(n_slots));
  }
  // Ensure every touched correction entry is reset to zero and the in-use flag
  // is released on scope exit even if slot(k) or value(k) throws mid-loop.
  struct TouchGuard {
    ScratchArena* arena;
    bool owned_reusable;
    Correction* corr;
    const size_t* idx;
    size_t* count;
    ~TouchGuard() {
      if (idx != nullptr) {
        for (size_t j = 0; j < *count; ++j) corr[idx[j]] = {};
      }
      if (owned_reusable) arena->set_scatter_in_use(false);
    }
  } guard{scratch, use_reusable, corrections, touched, &n_touched};

  // A run of values for one slot is added in registers.
  for (int64_t k = 0; k < n;) {
    const auto s = static_cast<size_t>(slot(k));
    double sum = slots[s];
    Correction c = corrections[s];
    const bool first_touch = (c.count == 0);
    do {
      const double b = value(k), next = sum + b;
      c.error +=
          std::abs(sum) >= std::abs(b) ? (sum - next) + b : (b - next) + sum;
      ++c.count;
      sum = next;
    } while (++k < n && static_cast<size_t>(slot(k)) == s);
    slots[s] = sum;
    corrections[s] = c;
    if (first_touch && touched != nullptr) touched[n_touched++] = s;
  }
  // Apply accumulated errors to slots with long sums and reset visited entries.
  const auto finish = [&](size_t s) {
    Correction& c = corrections[s];
    if (c.count > kPairwiseBlock && std::isfinite(slots[s]))
      slots[s] += c.error;
    c = {};
  };
  if (touched != nullptr) {
    for (size_t j = 0; j < n_touched; ++j) finish(touched[j]);
    n_touched = 0;
  } else if (n_slots <= n) {
    for (int64_t s = 0; s < n_slots; ++s) finish(static_cast<size_t>(s));
  } else {
    for (int64_t k = 0; k < n; ++k) finish(static_cast<size_t>(slot(k)));
  }
}

}  // namespace stanli

#endif
