// Immutable prep-computed pairwise distance table for data-invariant square
// isotropic OP_GP_COV calls, shared by stanlir_pass_data.cpp and
// runtime/kernels/matrix_gp.cpp. Mirrors SparseDataMatrix: when from_data is
// true, kernels bypass ctx.udata whenever EvalState::data_rebound is set.
#ifndef STANLI_GP_DIST_TABLE_HPP
#define STANLI_GP_DIST_TABLE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace stanli {

// Cap prep-time hoisting at 262,144 pairs (N <= 724; <= 4 MiB for d2 + dist).
inline constexpr size_t kGpMaxPrepPairs = 262144;

struct GpDistTable {
  int64_t n = 0;
  int64_t d = 0;
  bool from_data = false;
  bool has_dist = false;
  std::vector<double> d2;    // strict lower triangle in 10x10 block order
  std::vector<double> dist;  // populated when family != kGpExpQuad
};

template <typename F>
inline void for_gp_blocks(int64_t n, F&& fn) {
  constexpr int64_t block = 10;
  size_t p = 0;
  for (int64_t jb = 0; jb < n; jb += block) {
    const int64_t j_end = std::min(n, jb + block);
    for (int64_t ib = jb; ib < n; ib += block) {
      const int64_t i_end = std::min(n, ib + block);
      for (int64_t j = jb; j < j_end; ++j) {
        for (int64_t i = std::max(ib, j + 1); i < i_end; ++i, ++p) {
          fn(i, j, p);
        }
      }
    }
  }
}

inline size_t gp_pair_count(int64_t n) {
  return static_cast<size_t>(n) * static_cast<size_t>(n > 0 ? n - 1 : 0) / 2;
}

inline double gp_sq_dist_scalar(const double* a, const double* b, int64_t d) {
  double s = 0.0;
  for (int64_t k = 0; k < d; ++k) {
    const double diff = a[k] - b[k];
    s += diff * diff;
  }
  return s;
}

inline std::shared_ptr<GpDistTable> build_gp_dist_table(const double* x,
                                                        int64_t n, int64_t d,
                                                        bool need_dist,
                                                        bool from_data) {
  if (n <= 0 || d <= 0 || !x) return nullptr;
  const uint64_t un = static_cast<uint64_t>(n);
  const uint64_t pairs = un * (un - 1) / 2;
  if (pairs == 0 || pairs > kGpMaxPrepPairs) return nullptr;
  const size_t x_len = static_cast<size_t>(n) * static_cast<size_t>(d);
  for (size_t k = 0; k < x_len; ++k) {
    if (!std::isfinite(x[k])) return nullptr;
  }
  auto t = std::make_shared<GpDistTable>();
  t->n = n;
  t->d = d;
  t->from_data = from_data;
  t->has_dist = need_dist;
  t->d2.resize(static_cast<size_t>(pairs));
  for_gp_blocks(n, [&](int64_t i, int64_t j, size_t p) {
    t->d2[p] = gp_sq_dist_scalar(x + i * d, x + j * d, d);
  });
  if (need_dist) {
    t->dist.resize(static_cast<size_t>(pairs));
    for (size_t p = 0; p < static_cast<size_t>(pairs); ++p)
      t->dist[p] = std::sqrt(t->d2[p]);
  }
  return t;
}

}  // namespace stanli

#endif
