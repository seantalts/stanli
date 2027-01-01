// Shared immutable output projection over compiled parameter/transformed
// parameter/generated quantity views for both capi.cpp and bridgestan_abi.cpp.
#ifndef STANLI_OUTPUT_PROJECTION_HPP
#define STANLI_OUTPUT_PROJECTION_HPP

#include <stanli/compile.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace stanli {

struct OutputProjection {
  std::vector<CompiledModel::ParamView> cols;
  std::vector<int64_t> offsets;  // cols.size() + 1 cumulative scalar offsets
  size_t n_tp_start = 0;
  size_t n_gq_start = 0;
  std::array<int64_t, 4> counts{{0, 0, 0, 0}};

  static size_t flag_index(bool include_tp, bool include_gq) noexcept {
    return (include_tp ? 1u : 0u) | (include_gq ? 2u : 0u);
  }

  void init(std::vector<CompiledModel::ParamView> views, size_t tp_start,
            size_t gq_start) {
    cols = std::move(views);
    n_tp_start = tp_start <= cols.size() ? tp_start : cols.size();
    n_gq_start = gq_start <= cols.size() ? gq_start : cols.size();
    if (n_gq_start < n_tp_start) n_gq_start = n_tp_start;
    offsets.resize(cols.size() + 1);
    int64_t at = 0;
    for (size_t i = 0; i < cols.size(); ++i) {
      offsets[i] = at;
      at += cols[i].len;
    }
    offsets[cols.size()] = at;
    for (int f = 0; f < 4; ++f) {
      const bool tp = (f & 1) != 0;
      const bool gq = (f & 2) != 0;
      int64_t n = 0;
      for (const auto& s : slices(tp, gq)) {
        n += offsets[s.second] - offsets[s.first];
      }
      counts[(size_t)f] = n;
    }
  }

  int64_t total_len() const noexcept {
    return offsets.empty() ? 0 : offsets.back();
  }

  int64_t count(bool include_tp, bool include_gq) const noexcept {
    return counts[flag_index(include_tp, include_gq)];
  }

  std::vector<std::pair<size_t, size_t>> slices(bool include_tp,
                                                bool include_gq) const {
    std::vector<std::pair<size_t, size_t>> r;
    r.emplace_back(size_t(0), include_tp ? n_gq_start : n_tp_start);
    if (include_gq) r.emplace_back(n_gq_start, cols.size());
    return r;
  }

  // Copies the selected view slices directly out of a finished Executor into
  // `out` without allocating an intermediate full row buffer.
  void write_selected(const Executor& ex, bool include_tp, bool include_gq,
                      double* out) const {
    int64_t at = 0;
    for (const auto& s : slices(include_tp, include_gq)) {
      for (size_t i = s.first; i < s.second; ++i) {
        const auto& v = cols[i];
        const double* p = ex.value_ptr(v.slot);
        for (int64_t k = 0; k < v.len; ++k) out[at++] = p[v.storage_index(k)];
      }
    }
  }

  void write_all(const Executor& ex, double* out) const {
    write_selected(ex, true, true, out);
  }

  std::vector<std::string> names(bool include_tp, bool include_gq) const {
    std::vector<std::string> flat;
    for (const auto& s : slices(include_tp, include_gq)) {
      for (size_t i = s.first; i < s.second; ++i) {
        cols[i].append_names(flat);
      }
    }
    return flat;
  }

  static void copy_views(const std::vector<CompiledModel::ParamView>& views,
                         const Executor& ex, double* out) {
    int64_t at = 0;
    for (const auto& v : views) {
      const double* p = ex.value_ptr(v.slot);
      for (int64_t i = 0; i < v.len; ++i) out[at++] = p[v.storage_index(i)];
    }
  }
};

}  // namespace stanli

#endif  // STANLI_OUTPUT_PROJECTION_HPP
