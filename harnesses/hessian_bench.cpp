// Time and memory of stanli_hessian through the C ABI.
//
//   hessian_bench N iid|dense [reps]
//
// iid:   x ~ normal(0, 1), a gradient that costs O(N).
// dense: target += -0.5 * quad_form(A, x) with a tridiagonal N x N data
//        matrix A, a gradient that costs O(N^2).
//
// It prints the warm gradient time, the minimum and median of `reps` Hessian
// calls, and how far the process's peak physical footprint rose above its
// footprint just before the first Hessian call (macOS task_vm_info; elsewhere
// the peak resident set). The model and the caller's n x n output buffer are
// allocated, and the buffer touched, before that reference point, so the
// rise is the scratch memory of the call itself, unless an earlier peak
// (peak_before_mb, from compiling the model) was already higher.
//
// Build against an installed or built libstanli, for example:
//   clang++ -O2 -std=c++17 -I runtime/include harnesses/hessian_bench.cpp \
//     -L build-rel -lstanli -Wl,-rpath,$PWD/build-rel -o /tmp/hessian_bench
#include <stanli/capi.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#else
#include <sys/resource.h>
#endif

namespace {

struct Footprint {
  double now_mb = 0;
  double peak_mb = 0;
};

Footprint footprint() {
  Footprint f;
#if defined(__APPLE__)
  task_vm_info_data_t v{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &count) ==
      KERN_SUCCESS) {
    f.now_mb = (double)v.phys_footprint / 1048576.0;
    f.peak_mb = (double)v.ledger_phys_footprint_peak / 1048576.0;
  }
#else
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  f.now_mb = f.peak_mb = (double)u.ru_maxrss / 1024.0;
#endif
  return f;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
      .count();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: hessian_bench N iid|dense [reps]\n");
    return 2;
  }
  const int N = std::atoi(argv[1]);
  const std::string kind = argv[2];
  const int reps = argc > 3 ? std::max(1, std::atoi(argv[3])) : 3;
  const bool iid = kind == "iid";
  const std::string code =
      iid ? "data{int N;} parameters{vector[N] x;} model{ x ~ normal(0,1); }"
          : "data{int N; matrix[N,N] A;} parameters{vector[N] x;} "
            "model{ target += -0.5 * quad_form(A, x); }";
  std::string data = "{\"N\":" + std::to_string(N);
  if (!iid) {
    data += ",\"A\":[";
    for (int i = 0; i < N; ++i) {
      data += i ? ",[" : "[";
      for (int j = 0; j < N; ++j) {
        data += j ? "," : "";
        data += i == j ? "2.0" : (std::abs(i - j) == 1 ? "0.5" : "0.0");
      }
      data += "]";
    }
    data += "]";
  }
  data += "}";
  char err[4096] = "";
  stanli_model_opts opts;
  stanli_model_opts_init(&opts);
  stanli_model* m = stanli_model_new_from_stan(
      code.c_str(), nullptr, data.c_str(), &opts, err, sizeof err);
  if (m == nullptr) {
    std::fprintf(stderr, "%s\n", err);
    return 1;
  }
  std::string().swap(data);
  const int64_t n = stanli_n_unconstrained(m);
  std::vector<double> q((size_t)n, 0.1), g((size_t)n), h((size_t)(n * n), 0.0);
  double lp = 0;
  auto t0 = std::chrono::steady_clock::now();
  int grads = 0;
  do {
    stanli_grad(m, q.data(), 1, &lp, g.data(), nullptr, 0);
    ++grads;
  } while (seconds_since(t0) < 0.2);
  const double grad_us = seconds_since(t0) / grads * 1e6;
  const Footprint before = footprint();
  std::vector<double> times;
  int rc = 0;
  for (int r = 0; r < reps; ++r) {
    t0 = std::chrono::steady_clock::now();
    rc |= stanli_hessian(m, q.data(), &lp, g.data(), h.data(), nullptr, err,
                         sizeof err);
    times.push_back(seconds_since(t0) * 1e6);
  }
  const Footprint after = footprint();
  std::sort(times.begin(), times.end());
  const double median = times[times.size() / 2];
  std::printf(
      "%s n=%lld rc=%d reps=%d hessian_min_us=%.1f hessian_median_us=%.1f "
      "grad_us=%.3f grads_equiv=%.1f (2n+1=%lld) H00=%.17g "
      "footprint_before_mb=%.1f peak_before_mb=%.1f peak_rise_mb=%.1f "
      "scratch16n2_mb=%.1f\n",
      kind.c_str(), (long long)n, rc, reps, times.front(), median, grad_us,
      times.front() / grad_us, (long long)(2 * n + 1), h[0], before.now_mb,
      before.peak_mb, after.peak_mb - before.now_mb,
      16.0 * (double)n * (double)n / 1048576.0);
  stanli_model_free(m);
  return rc;
}
