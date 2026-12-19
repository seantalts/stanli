// Per-gradient latency at fixed points, or file-to-bound-executor latency
// with --prep (no warmup; one gradient after the timed preparation, or
// --gradients N,N,... of them). The timed modes compile StanLIR programs
// inline, so that warmup ends with compiled code; --prep compiles as a
// sampler does, in the background. --profile, or STANLI_PROFILE=1 with a
// count, interprets N gradients at the first point and prints the op
// profile (stanlir_profile.hpp) instead of timings.
#include <stanli/compile.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_profile.hpp>
#include <stanli/rejection.hpp>

#include <stan/math.hpp>
#include "benchmark_timer.hpp"

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
  stanli::ParallelWriteArray parallel_wa = stanli::ParallelWriteArray::Auto;
  std::vector<char*> kept;
  std::vector<long> checkpoints;
  // A tool variable here, read in every build (the runtime reads the same
  // name as a developer switch).
  const char* profile_env = std::getenv("STANLI_PROFILE");
  bool profile = profile_env && profile_env[0] && profile_env[0] != '0';
  const char* out_env = std::getenv("STANLI_PROFILE_OUT");
  std::string profile_out = out_env ? out_env : "";
  std::string points_file;
  for (int i = 0; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i >= 3 && arg == "--profile") {
      profile = true;
    } else if (i >= 4 && arg == "--profile-out" && i + 1 < argc) {
      profile_out = argv[++i];
    } else if (i >= 4 && profile && arg == "--points-file" && i + 1 < argc) {
      points_file = argv[++i];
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
    } else if (i >= 4 && arg == "--gradients" && i + 1 < argc) {
      std::stringstream list(argv[++i]);
      for (std::string tok; std::getline(list, tok, ',');)
        checkpoints.push_back(std::atol(tok.c_str()));
      for (size_t k = 0; k < checkpoints.size(); ++k)
        if (checkpoints[k] <= 0 ||
            (k && checkpoints[k] <= checkpoints[k - 1])) {
          std::fprintf(stderr,
                       "bench_grad: --gradients takes increasing counts\n");
          return 2;
        }
    } else {
      kept.push_back(argv[i]);
    }
  }
  argc = static_cast<int>(kept.size());
  argv = kept.data();
  if (argc < 3 + !profile) {
    std::fprintf(stderr,
                 "usage: bench_grad model.mir data.json N|--prep|--timed "
                 "[--parallel-wa=auto|off|force] "
                 "[--gradients N,N,... (with --prep)] [--warmup-ms N "
                 "--measure-ms N --points N | "
                 "--points-file PATH]\n"
                 "       bench_grad model.mir data.json [N] --profile "
                 "[--points-file PATH] [--profile-out PATH]\n");
    return 2;
  }
  if (profile) {
    if (argc > 4 || (argc == 4 && std::atoi(argv[3]) <= 0)) {
      std::fprintf(stderr, "bench_grad: --profile takes a gradient count\n");
      return 2;
    }
    stanli::ir::set_profiling(true);
  }
  const bool prep_only = !profile && std::string(argv[3]) == "--prep";
  const bool timed = !profile && std::string(argv[3]) == "--timed";
  const int N = prep_only || timed ? 0 : argc > 3 ? std::atoi(argv[3]) : 0;
  if (!prep_only)
    stanli::ir::set_jit_compile_default(stanli::ir::JitCompile::Inline);
  if (!profile && !prep_only && !timed && N <= 0) {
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
    compile_options.parallel_write_array = parallel_wa;
    cm = stanli::compile_model(mir_text, data, 1, compile_options);
    compile_ns = prep_ns(pt);
  }
  data = stanli::DataMap();
  pt = prep_now();
  stanli::Executor ex(std::move(cm.program));
  const int64_t executor_ns = prep_ns(pt);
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
  const auto one = [&]() {
    Eigen::Map<Eigen::VectorXd>(ex.params_data(), n) = q;
    if (grad.size() != n) grad.resize(n);
    try {
      lp = ex.gradient(grad.data());
    } catch (const std::exception& e) {
      if (stanli::ends_run(e)) throw;
      lp = -std::numeric_limits<double>::infinity();
      grad.setZero();
    }
  };
  if (profile) {
    // The first point of the file (the corpus's reference run), or the
    // fixed first point. One gradient first, so that the profile leaves
    // out what the first one allocates; then N, or as many as fill about a
    // quarter of a second.
    if (!points_file.empty()) {
      std::ifstream file(points_file);
      std::ostringstream text;
      text << file.rdbuf();
      const auto points = stanli_benchmark::parse_points(text.str());
      if ((int64_t)points.front().size() != n)
        throw std::invalid_argument("the point does not fit the model");
      q = Eigen::Map<const Eigen::VectorXd>(points.front().data(), n);
    }
    one();
    stanli::ir::profile_reset();
    const Time start = Clock::now();
    int runs = 0;
    while (
        N > 0
            ? runs < N
            : runs < 3 ||
                  std::chrono::duration<double>(Clock::now() - start).count() <
                      0.25) {
      one();
      ++runs;
    }
    std::fprintf(stderr, "bench_grad: profile of %d gradients, lp %.17g\n",
                 runs, lp);
    stanli::ir::profile_report(profile_out);
    return 0;
  }
  if (prep_only) {
    const int64_t total_ns = prep_ns(driver_start);
    report_driver(total_ns, -1, 0);
    const long long prep_rss = peak_rss_bytes();
    double first_gradient_s = std::nan("");
    std::vector<double> at(checkpoints.size(), std::nan(""));
    try {
      const Time g0 = Clock::now();
      one();
      first_gradient_s =
          std::chrono::duration<double>(Clock::now() - g0).count();
      long done = 1;
      for (size_t k = 0; k < checkpoints.size(); ++k) {
        for (; done < checkpoints[k]; ++done) one();
        at[k] = std::chrono::duration<double>(Clock::now() - g0).count();
      }
    } catch (const std::exception&) {
    }
    // <prep seconds> <n_params> <peak RSS bytes after prep, -1 if unknown>
    // <first gradient seconds, nan if it threw>, then the seconds from the
    // start of the first gradient to the end of each --gradients count.
    std::printf("%.9f %lld %lld %.9f", total_ns / 1e9, (long long)n, prep_rss,
                first_gradient_s);
    for (double t : at) std::printf(" %.9f", t);
    std::printf("\n");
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
