// Per-gradient latency at fixed points, or file-to-bound-executor latency
// with --prep (no warmup; one gradient after the timed preparation).
#include <stanli/compile.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/model_adapter.hpp>

#include <stan/math.hpp>
#include "benchmark_timer.hpp"

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static long long peak_rss_bytes() {
#ifdef _WIN32
  return -1;
#else
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) return -1;
#ifdef __APPLE__
  return (long long)ru.ru_maxrss;
#else
  return (long long)ru.ru_maxrss * 1024;
#endif
#endif
}

static std::string slurp(const char* p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int benchmark_main(int argc, char** argv) {
  bool fast_math = false;
  stanli::ParallelWriteArray parallel_wa = stanli::ParallelWriteArray::Auto;
  std::vector<char*> kept;
  for (int i = 0; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i >= 4 && arg == "--fast-math") {
      fast_math = true;
    } else if (i >= 4 && arg.rfind("--parallel-wa=", 0) == 0) {
      const std::string mode = arg.substr(sizeof("--parallel-wa=") - 1);
      if (mode == "auto") {
        parallel_wa = stanli::ParallelWriteArray::Auto;
      } else if (mode == "off") {
        parallel_wa = stanli::ParallelWriteArray::Off;
      } else if (mode == "force") {
        parallel_wa = stanli::ParallelWriteArray::Force;
      } else {
        std::fprintf(stderr,
                     "bench_grad: --parallel-wa is auto, off or force\n");
        return 2;
      }
    } else {
      kept.push_back(argv[i]);
    }
  }
  argc = static_cast<int>(kept.size());
  argv = kept.data();
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: bench_grad model.mir data.json N|--prep|--timed "
                 "[--fast-math] [--parallel-wa=auto|off|force] [--warmup-ms N "
                 "--measure-ms N --points N | "
                 "--points-file PATH]\n");
    return 2;
  }
  const bool prep_only = std::string(argv[3]) == "--prep";
  const bool timed = std::string(argv[3]) == "--timed";
  const int N = prep_only || timed ? 0 : std::atoi(argv[3]);
  if (!prep_only && !timed && N <= 0) {
    std::fprintf(stderr, "bench_grad: N must be positive\n");
    return 2;
  }
  using Clock = std::chrono::steady_clock;
  using Time = Clock::time_point;
  const char* prep_env = std::getenv("STANLI_PROFILE_PREP");
  const bool prep_profile = prep_env && prep_env[0] != '0';
  const bool measure_prep = prep_profile || prep_only;
  const auto prep_now = [&]() { return measure_prep ? Clock::now() : Time{}; };
  const auto prep_ns = [&](Time from) {
    return measure_prep ? std::chrono::duration_cast<std::chrono::nanoseconds>(
                              Clock::now() - from)
                              .count()
                        : int64_t{0};
  };
  const Time driver_start = prep_now();
  Time pt = prep_now();
  int64_t data_bytes = 0;
  int64_t read_data_ns = 0;
  int64_t parse_data_ns = 0;
  stanli::DataMap data;
  {
    const std::string data_text = slurp(argv[2]);
    read_data_ns = prep_ns(pt);
    data_bytes = static_cast<int64_t>(data_text.size());
    pt = prep_now();
    data = stanli::DataMap::from_json(data_text);
    parse_data_ns = prep_ns(pt);
  }
  int64_t mir_bytes = 0;
  int64_t read_mir_ns = 0;
  int64_t compile_ns = 0;
  stanli::CompiledModel cm;
  {
    pt = prep_now();
    const std::string mir_text = slurp(argv[1]);
    read_mir_ns = prep_ns(pt);
    mir_bytes = static_cast<int64_t>(mir_text.size());
    pt = prep_now();
    stanli::CompileOptions compile_options;
    compile_options.fast_math = fast_math;
    compile_options.parallel_write_array = parallel_wa;
    cm = stanli::compile_model(mir_text, data, 1, compile_options);
    compile_ns = prep_ns(pt);
  }
  data = stanli::DataMap();
  pt = prep_now();
  stanli::Executor ex(std::move(cm.program));
  const int64_t executor_ns = prep_ns(pt);
  // STANLI_BENCH_THREADS=N times the gradient with a chain team of N
  // threads, as threads_per_chain = N gives a chain.
  std::unique_ptr<stanli::ReduceExecutionContext> team;
  struct ReportRows {
    ~ReportRows() {
      if (!std::getenv("STANLI_BENCH_THREADS")) return;
      const stanli::RowDispatchCounts c = stanli::row_dispatch_counts();
      std::fprintf(stderr,
                   "bench_grad: row chunks on a team %lld, serial %lld\n",
                   (long long)c.team, (long long)c.serial);
    }
  } report_rows;
  if (const char* t = std::getenv("STANLI_BENCH_THREADS");
      t && std::atoi(t) > 1) {
    team = std::make_unique<stanli::ReduceExecutionContext>(std::atoi(t));
    ex.set_reduce_context(team.get());
  }
  const auto report_driver = [&](int64_t total_ns, int64_t warm_ns,
                                 int warm_evals) {
    if (!prep_profile) return;
    std::fprintf(
        stderr, "stanli_prep graph=driver stage=read_data ns=%lld bytes=%lld\n",
        (long long)read_data_ns, (long long)data_bytes);
    std::fprintf(stderr, "stanli_prep graph=driver stage=parse_data ns=%lld\n",
                 (long long)parse_data_ns);
    std::fprintf(stderr,
                 "stanli_prep graph=driver stage=read_mir ns=%lld bytes=%lld\n",
                 (long long)read_mir_ns, (long long)mir_bytes);
    std::fprintf(stderr, "stanli_prep graph=driver stage=compile ns=%lld\n",
                 (long long)compile_ns);
    std::fprintf(stderr, "stanli_prep graph=driver stage=executor ns=%lld\n",
                 (long long)executor_ns);
    if (warm_ns >= 0)
      std::fprintf(stderr,
                   "stanli_prep graph=driver stage=warmup ns=%lld evals=%d\n",
                   (long long)warm_ns, warm_evals);
    std::fprintf(stderr, "stanli_prep graph=driver stage=total ns=%lld\n",
                 (long long)total_ns);
  };
  const int64_t n = ex.n_params();
  Eigen::VectorXd q = Eigen::Map<const Eigen::VectorXd>(
      stanli_benchmark::evaluation_point(0, n).data(), n);
  Eigen::VectorXd grad(n);
  double sink = 0;
  double lp = 0;
  stanli::ExecutorModel model(ex);
  stan::callbacks::logger logger;
  const auto one = [&]() { stan::model::gradient(model, q, lp, grad, logger); };
  if (prep_only) {
    const int64_t total_ns = prep_ns(driver_start);
    report_driver(total_ns, -1, 0);
    const long long prep_rss = peak_rss_bytes();
    double first_gradient_s = std::nan("");
    try {
      const Time g0 = Clock::now();
      one();
      first_gradient_s =
          std::chrono::duration<double>(Clock::now() - g0).count();
    } catch (const std::exception&) {
    }
    // <prep seconds> <n_params> <peak RSS bytes after prep, -1 if unknown>
    // <first gradient seconds, nan if it threw>.
    std::printf("%.9f %lld %lld %.9f\n", total_ns / 1e9, (long long)n, prep_rss,
                first_gradient_s);
    return 0;
  }
  if (timed) {
    const auto opts = stanli_benchmark::options(argc, argv, 4);
    stanli_benchmark::timed(
        opts, n,
        [&](const std::vector<double>& point) {
          q = Eigen::Map<const Eigen::VectorXd>(point.data(), n);
        },
        one,
        [&]() {
          std::vector<double> out{lp};
          out.insert(out.end(), grad.data(), grad.data() + n);
          return out;
        });
    return 0;
  }
  // Warm up by time, not by count: 1000 evaluations is nothing on a scalar
  // model and 90 seconds on an ODE one.
  int warmup_evals = 0;
  const auto legacy_one = [&]() {
    one();
    sink += lp;
  };
  const Time warmup_start = prep_now();
  warmup_evals = static_cast<int>(
      stanli_benchmark::window(legacy_one, 200'000'000, 1, true).iterations);
  const int64_t warmup_ns = prep_ns(warmup_start);
  const int64_t driver_ns = prep_ns(driver_start);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) legacy_one();
  auto t1 = std::chrono::steady_clock::now();
  const double ns =
      std::chrono::duration<double, std::nano>(t1 - t0).count() / N;
  // Forward-only, for splitting a cost between the two sweeps.
  auto t2 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) ex.run_forward_only();
  auto t3 = std::chrono::steady_clock::now();
  const double fwd_ns =
      std::chrono::duration<double, std::nano>(t3 - t2).count() / N;
  report_driver(driver_ns, warmup_ns, warmup_evals);
  // Machine-readable: <ns/grad> <sink> <ns/forward> <n_params>.
  std::printf("%.1f %.6g %.1f %lld\n", ns, sink, fwd_ns, (long long)n);
  return 0;
}

int main(int argc, char** argv) {
  try {
    return benchmark_main(argc, argv);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "bench_grad: %s\n", error.what());
    return 1;
  }
}
