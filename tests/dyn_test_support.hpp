// Shared test helpers, independent reference-array semantics, and JSONL
// execution-evidence reporter for dynamic-container Phase 1 tests.
#ifndef STANLI_TESTS_DYN_TEST_SUPPORT_HPP
#define STANLI_TESTS_DYN_TEST_SUPPORT_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_interp.hpp>
#include <stanli/stanlir_kernels.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli_dyn_test {

using namespace stanli::ir;

struct CaseRecord {
  std::string id;
  std::string backend;
  std::string config;
  std::string run_id;
  bool passed = false;
  int oracle_checks = 0;
  uint64_t dyn_ops_executed = 0;
  uint64_t dyn_kernels_executed = 0;
  std::string note;
};

class EvidenceReporter {
 public:
  void begin_case(const std::string& id,
                  const std::string& backend = "interp") {
    const char* cfg = std::getenv("STANLI_DYN_CONFIG");
    const char* rid = std::getenv("STANLI_DYN_RUN_ID");
    cur_ = CaseRecord{id,
                      backend,
                      (cfg && *cfg) ? cfg : "default",
                      (rid && *rid) ? rid : "local",
                      true,
                      0,
                      0,
                      0,
                      {}};
    dyn_telemetry_reset();
    active_ = true;
    cur_failures_ = 0;
  }

  void record_check(bool ok, const std::string& label = {},
                    const std::string& detail = {}) {
    if (active_) ++cur_.oracle_checks;
    if (!ok) {
      ++total_failures_;
      if (active_) {
        ++cur_failures_;
        cur_.passed = false;
        if (cur_.note.empty()) cur_.note = label;
      }
      std::fprintf(stderr, "FAIL: %s%s%s\n", label.c_str(),
                   detail.empty() ? "" : " - ", detail.c_str());
    }
  }

  void check_near(double got, double want, double tol,
                  const std::string& label) {
    const bool ok = std::isfinite(got) && std::isfinite(want) &&
                    std::fabs(got - want) <= tol * (1.0 + std::fabs(want));
    if (!ok) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "got=%.12g want=%.12g tol=%.3g", got,
                    want, tol);
      record_check(false, label, buf);
    } else {
      record_check(true);
    }
  }

  bool end_case(bool require_nonzero_checks = true) {
    if (!active_) return false;
    cur_.dyn_ops_executed = dyn_telemetry_ops_executed();
    cur_.dyn_kernels_executed = dyn_telemetry_kernels_executed();
    if (require_nonzero_checks && cur_.oracle_checks == 0) {
      cur_.passed = false;
      cur_.note = "zero oracle checks executed";
      ++total_failures_;
      std::fprintf(stderr, "FAIL: %s - zero oracle checks executed\n",
                   cur_.id.c_str());
    }
    records_.push_back(cur_);
    active_ = false;
    return cur_.passed;
  }

  int total_failures() const { return total_failures_; }
  const std::vector<CaseRecord>& records() const { return records_; }

  bool write_jsonl_if_requested() const {
    const char* path = std::getenv("STANLI_DYN_EVIDENCE");
    if (!path || !*path) return true;
    std::ofstream out(path, std::ios::out | std::ios::app);
    if (!out) {
      std::fprintf(stderr, "FAIL: could not open STANLI_DYN_EVIDENCE=%s\n",
                   path);
      return false;
    }
    auto esc = [](const std::string& s) {
      std::string r;
      for (char c : s) {
        if (c == '"' || c == '\\') r.push_back('\\');
        if (c == '\n' || c == '\r')
          r.push_back(' ');
        else
          r.push_back(c);
      }
      return r;
    };
    for (const CaseRecord& rec : records_) {
      out << "{\"id\":\"" << esc(rec.id) << "\",\"backend\":\""
          << esc(rec.backend) << "\",\"config\":\"" << esc(rec.config)
          << "\",\"run_id\":\"" << esc(rec.run_id)
          << "\",\"passed\":" << (rec.passed ? "true" : "false")
          << ",\"oracle_checks\":" << rec.oracle_checks
          << ",\"dyn_ops_executed\":" << rec.dyn_ops_executed
          << ",\"dyn_kernels_executed\":" << rec.dyn_kernels_executed
          << ",\"note\":\"" << esc(rec.note) << "\"}\n";
    }
    return static_cast<bool>(out);
  }

 private:
  CaseRecord cur_;
  bool active_ = false;
  int cur_failures_ = 0;
  int total_failures_ = 0;
  std::vector<CaseRecord> records_;
};

template <typename Fn>
bool throws_any(Fn&& fn) {
  try {
    fn();
    return false;
  } catch (const std::exception&) {
    return true;
  }
}

template <typename Ex, typename Fn>
bool throws_type(Fn&& fn) {
  try {
    fn();
    return false;
  } catch (const Ex&) {
    return true;
  } catch (...) {
    return false;
  }
}

inline void expect_valid(EvidenceReporter& rep, const Module& m, IrStage stage,
                         const std::string& label) {
  VerifyError err;
  const bool ok = verify_module(m, stage, &err, label.c_str());
  rep.record_check(ok, "verify(" + label + ")", err.message);
}

inline AdResult prepare_ad(EvidenceReporter& rep, Module& m, uint32_t fn,
                           AdOptions opt = {}, bool run_opt_passes = false) {
  expect_valid(rep, m, IrStage::High, "pre-AD");
  if (run_opt_passes) {
    PassOptions po;
    pass_const_fold_and_licm(m, fn, po);
    pass_cse(m, fn, po);
    pass_eigen_share(m, fn);
    pass_forward_stores_and_inplace(m, fn, po);
    pass_vectorize_for_interp(m, fn);
    pass_split_target_sums(m, fn, po);
    pass_fuse_gp_diagonal_updates(m, fn);
    expect_valid(rep, m, IrStage::High, "post-opt");
  }
  AdResult ad = build_reverse_ad(m, fn, opt);
  if (run_opt_passes && ad.bwd_fn != kNone) run_post_ad_passes(m, ad.bwd_fn);
  expect_valid(rep, m, IrStage::PostAD, "post-AD");
  lower_to_core(m);
  expect_valid(rep, m, IrStage::Core, "core");
  layout_values(m);
  expect_valid(rep, m, IrStage::Core, "laid-out");
  return ad;
}

inline void check_fd_grad(EvidenceReporter& rep, InterpRunner& r,
                          const std::vector<double>& x,
                          const std::string& label, double h = 1e-6,
                          double tol = 1e-5) {
  std::vector<double> grad(x.size(), 0.0);
  (void)r.gradient(x.data(), 1.0, grad.data());
  for (size_t i = 0; i < x.size(); ++i) {
    std::vector<double> xp = x, xm = x;
    xp[i] += h;
    xm[i] -= h;
    const double lp = r.forward_double(xp.data());
    const double lm = r.forward_double(xm.data());
    const double fd = (lp - lm) / (2.0 * h);
    rep.check_near(grad[i], fd, tol, label + "[d/dx" + std::to_string(i) + "]");
  }
}

inline void check_fd_dual_step(EvidenceReporter& rep, InterpRunner& r,
                               const std::vector<double>& x,
                               const std::string& label, double h = 1e-5,
                               double tol = 1e-4) {
  check_fd_grad(rep, r, x, label + "@h", h, tol);
  check_fd_grad(rep, r, x, label + "@h/2", h * 0.5, tol);
}

inline int count_dyn_ops(const Module& m, uint32_t fn_idx) {
  int count = 0;
  std::vector<RegionId> stack{m.functions[fn_idx].body};
  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    for (OpId oi : m.regions[r.v].ops) {
      const Op& op = m.op(oi);
      if (is_dyn_op(op.kind)) ++count;
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }
  return count;
}

// Reference array model matching StanLIR's indexing layout:
// column-major for rank 1/2 (vectors/matrices), row-major for rank 3/4.
struct RefArray {
  uint32_t rank = 1;
  int32_t dims[4] = {0, 1, 1, 1};
  std::vector<double> data;

  static RefArray make(const std::vector<int32_t>& ds, double fill = 0.0) {
    RefArray a;
    a.rank = static_cast<uint32_t>(ds.size());
    int64_t n = 1;
    for (size_t k = 0; k < ds.size(); ++k) {
      a.dims[k] = ds[k];
      n *= ds[k];
    }
    a.data.assign(static_cast<size_t>(n), fill);
    return a;
  }

  int64_t lin0(const std::vector<int32_t>& idx) const {
    if (idx.size() != rank) throw std::invalid_argument("RefArray: rank");
    for (uint32_t k = 0; k < rank; ++k) {
      if (idx[k] < 0 || idx[k] >= dims[k])
        throw std::out_of_range("RefArray: OOB");
    }
    if (rank == 1) return idx[0];
    if (rank == 2) return idx[0] + static_cast<int64_t>(idx[1]) * dims[0];
    int64_t off = 0;
    for (uint32_t k = 0; k < rank; ++k) off = off * dims[k] + idx[k];
    return off;
  }

  double load(const std::vector<int32_t>& idx) const {
    return data[static_cast<size_t>(lin0(idx))];
  }
  RefArray store(const std::vector<int32_t>& idx, double v) const {
    RefArray out = *this;
    out.data[static_cast<size_t>(lin0(idx))] = v;
    return out;
  }
  RefArray gather(const std::vector<int32_t>& idx) const {
    RefArray out = make({static_cast<int32_t>(idx.size())});
    for (size_t k = 0; k < idx.size(); ++k) out.data[k] = load({idx[k]});
    return out;
  }
  RefArray scatter_add(const std::vector<int32_t>& idx,
                       const std::vector<double>& vals) const {
    RefArray out = *this;
    for (size_t k = 0; k < idx.size(); ++k)
      out.data[static_cast<size_t>(lin0({idx[k]}))] += vals[k];
    return out;
  }
  RefArray scatter_assign(const std::vector<int32_t>& idx,
                          const std::vector<double>& vals) const {
    RefArray out = *this;
    for (size_t k = 0; k < idx.size(); ++k)
      out.data[static_cast<size_t>(lin0({idx[k]}))] = vals[k];
    return out;
  }
};

}  // namespace stanli_dyn_test

#endif  // STANLI_TESTS_DYN_TEST_SUPPORT_HPP
