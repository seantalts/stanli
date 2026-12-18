// NUTS, the default method. Each chain writes its rows as it stores them:
// to stdout, chain after chain, as stanli_run always has, or to the chain's
// own CmdStan CSV file.
//
// A file needs the step size and inverse metric between the saved warmup
// rows and the sampling rows, and those are known only when the chain
// finishes. So the sampling rows go to a temporary spool, and are copied
// after the adaptation block once the chain is done.
#include "../chain_csv.hpp"
#include "cmdstan_csv.hpp"
#include "run.hpp"

#include "../json_value.hpp"

#include <stanli/compile.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/diagnose.hpp>
#include <stanli/nuts.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/rng_draw.hpp>

#include <utility>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace stanli::cli {

namespace {

const std::string kSample = "method/sample";
const std::string kAdapt = kSample + "/adapt";
const std::string kHmc = kSample + "/algorithm/hmc";

// The NUTS settings from the arguments, checked by CmdStan's rules.
stanli::NutsConfig nuts_config(const Arguments& a) {
  stanli::NutsConfig cfg;
  cfg.seed = seed_of(a);
  cfg.chain_id = first_chain_id(a, int_arg(a, kSample + "/num_chains", 1));
  cfg.warmup = int_arg(a, kSample + "/num_warmup", 0);
  cfg.samples = int_arg(a, kSample + "/num_samples", 0);
  cfg.thin = int_arg(a, kSample + "/thin", 1);
  cfg.save_warmup = a.flag(kSample + "/save_warmup");
  cfg.adapt = a.flag(kAdapt + "/engaged");
  cfg.delta = a.real(kAdapt + "/delta");
  cfg.gamma = a.real(kAdapt + "/gamma");
  cfg.kappa = a.real(kAdapt + "/kappa");
  cfg.t0 = a.real(kAdapt + "/t0");
  cfg.init_buffer = int_arg(a, kAdapt + "/init_buffer", 0);
  cfg.term_buffer = int_arg(a, kAdapt + "/term_buffer", 0);
  cfg.window = int_arg(a, kAdapt + "/window", 1);
  cfg.max_depth = int_arg(a, kHmc + "/engine/nuts/max_depth", 1);
  const std::string& metric = a.text(kHmc + "/metric");
  cfg.metric = metric == "unit_e"    ? stanli::Metric::Unit
               : metric == "dense_e" ? stanli::Metric::Dense
                                     : stanli::Metric::Diag;
  cfg.step_size = a.real(kHmc + "/stepsize");
  cfg.stepsize_jitter = a.real(kHmc + "/stepsize_jitter");
  require(cfg.step_size > 0, "stepsize must be a number > 0");
  require(cfg.stepsize_jitter >= 0 && cfg.stepsize_jitter <= 1,
          "stepsize_jitter must be a number from 0 to 1");
  // The sampler takes any target acceptance rate strictly between 0 and 1,
  // as stanli_run always has; the C API's floor of 0.1 does not apply here.
  require(cfg.delta > 0 && cfg.delta < 1,
          "adapt delta must be a number > 0 and < 1");
  require(cfg.gamma > 0, "adapt gamma must be a number > 0");
  require(cfg.kappa > 0, "adapt kappa must be a number > 0");
  require(cfg.t0 > 0, "adapt t0 must be a number > 0");
  std::string init_file;
  init_radius_of(a, cfg.init_radius, init_file);
  return cfg;
}

// metric_file: CmdStan's {"inv_metric": [...]}, a vector for diag_e and a
// matrix for dense_e.
std::vector<double> read_metric_file(const std::string& path,
                                     stanli::Metric metric) {
  const auto doc = stanli::json::Value::parse(read_text_file(path));
  const auto& m = doc.at("inv_metric");
  std::vector<double> out;
  for (const auto& entry : m) {
    if (metric == stanli::Metric::Dense) {
      for (const auto& v : entry) out.push_back(v.get<double>());
    } else {
      out.push_back(entry.get<double>());
    }
  }
  return out;
}

// CmdStan's adaptation block, which follows the saved warmup rows.
std::string adaptation_comments(const stanli::NutsConfig& cfg,
                                const stanli::SamplingReport& report,
                                int digits) {
  // CmdStan writes this line even when adaptation was off.
  std::string out = "# Adaptation terminated\n";
  out += "# Step size = " + format_number(report.step_size, digits) + "\n";
  const auto& m = report.inv_metric;
  const auto row = [&](size_t begin, size_t n) {
    std::string line = "# ";
    for (size_t i = 0; i < n; ++i)
      line += (i ? ", " : "") + format_number(m[begin + i], digits);
    return line + "\n";
  };
  if (cfg.metric == stanli::Metric::Unit) {
    out += "# No free parameters for unit metric\n";
  } else if (cfg.metric == stanli::Metric::Diag) {
    out += "# Diagonal elements of inverse mass matrix:\n" + row(0, m.size());
  } else {
    out += "# Elements of inverse mass matrix:\n";
    size_t n = 0;
    while (n * n < m.size()) ++n;
    for (size_t r = 0; r < n; ++r) out += row(r * n, n);
  }
  return out;
}

}  // namespace

int run_nuts(const Invocation& inv) {
  const Arguments& a = inv.args;
  const char* const program = inv.program.c_str();
  stanli::NutsConfig cfg = nuts_config(a);
  const int n_chains = int_arg(a, kSample + "/num_chains", 1);
  {
    // CmdStan's ranges for the shared fields, worded as the C API words them.
    stanli_sample_opts o;
    stanli_sample_opts_init(&o);
    o.seed = cfg.seed;
    o.chains = n_chains;
    o.chain_id = cfg.chain_id;
    o.warmup = cfg.warmup;
    o.samples = cfg.samples;
    o.thin = cfg.thin;
    // nuts_config checked delta already, against the sampler's own range.
    o.max_depth = cfg.max_depth;
    o.init_radius = cfg.init_radius;
    char err[512] = {0};
    if (stanli_sample_opts_check(&o, err, sizeof err) != 0)
      throw UsageError(err);
  }
  const bool to_file = inv.to_file();
  const bool want_stats = to_file || inv.sampler_stats;
  const bool want_summary = inv.print_summary || inv.print_diagnostics;
  const int digits = output_digits(a);
  // 0 means "one thread per chain", resolved once n_chains is known.
  // Threading does not change the draws -- they are byte-identical to a
  // sequential run -- so there is nothing to opt into.
  int n_threads = int_arg(a, "num_threads", 0);
  const bool threads_asked = a.given("num_threads");
  int threads_per_chain = int_arg(a, "threads_per_chain", 0);
  const bool threads_auto = threads_per_chain == 0;
  if (threads_auto) threads_per_chain = 1;
  if (threads_per_chain > 1 && !stanli::thread_safe_build())
    throw UsageError("within-chain threading requires a TLS-safe native build");
  if (n_threads <= 0) n_threads = n_chains;
  // Asking for threads on a build that cannot honour them is worth a word:
  // the run is correct either way, but it will not be as fast as asked.
  if (threads_asked && n_threads > 1 && !stanli::thread_safe_build()) {
    std::fprintf(stderr,
                 "%s: --num-threads %d ignored; this build is "
                 "single-threaded (stan-math's autodiff stack is not "
                 "thread-local without STAN_THREADS)\n",
                 program, n_threads);
    n_threads = 1;
  }
  std::vector<double> inv_metric;
  const std::string& metric_file = a.text(kHmc + "/metric_file");
  if (!metric_file.empty()) {
    require(cfg.metric != stanli::Metric::Unit,
            "metric_file does not apply to metric=unit_e");
    inv_metric = read_metric_file(metric_file, cfg.metric);
    cfg.inv_metric = inv_metric.data();
  }
  double unused_radius = 0;
  std::string init_file;
  init_radius_of(a, unused_radius, init_file);
  // Check the output paths now, so that a bad one fails in a moment rather
  // than after the model compiles, but open them only once every input has
  // been read: an output file that names an input would destroy it.
  const std::vector<std::string> out_paths = planned_outputs(inv, n_chains);

  using Clock = std::chrono::steady_clock;
  const auto timing_start = inv.timings ? Clock::now() : Clock::time_point{};
  const std::string mir = compile_model_source(inv);
  stanli::DataMap data = stanli::DataMap::from_json(read_data_json(a).c_str());
  stanli::CompileOptions compile_options;
  compile_options.reduce_sum_threads = threads_per_chain;
  stanli::CompiledModel cm =
      stanli::compile_model(mir, data, cfg.seed, compile_options);
  // The CSV carries the whole section; refuse rather than write short rows.
  if (cm.write_array) cm.write_array->require();
  const size_t metric_size =
      (size_t)(cfg.metric == stanli::Metric::Dense
                   ? cm.n_unconstrained * cm.n_unconstrained
                   : cm.n_unconstrained);
  if (!metric_file.empty() && inv_metric.size() != metric_size)
    throw std::runtime_error(
        metric_file + " holds " + std::to_string(inv_metric.size()) +
        " inverse metric values; this model needs " +
        std::to_string(metric_size) +
        (cfg.metric == stanli::Metric::Dense ? " (a square matrix)" : ""));
  std::vector<double> inits;
  if (!init_file.empty()) {
    // Constrained values, unconstrained once and shared by every chain.
    std::vector<double> q((size_t)cm.n_unconstrained);
    stanli::unconstrain_inits_json(cm, read_text_file(init_file).c_str(),
                                   q.data());
    for (int c = 0; c < n_chains; ++c)
      inits.insert(inits.end(), q.begin(), q.end());
  }
  std::vector<std::unique_ptr<OutputFile>> files;
  if (to_file)
    for (int c = 0; c < n_chains; ++c)
      files.push_back(std::make_unique<OutputFile>(out_paths[(size_t)c]));
  const auto reductions = (std::ptrdiff_t)cm.reduce_sum_chunks.size();
  const auto row_sites = (std::ptrdiff_t)cm.row_chunks.size();
  const auto parfor_sites = (std::ptrdiff_t)cm.parfor_chunks.size();
  stanli::Executor ex(std::move(cm.program));
  // One executor per chain: the arenas are per-evaluation mutable
  // state, and cloning shares the compiled program rather than lowering the
  // model again. Chain 0 runs on `ex` itself, so a one-chain run
  // allocates nothing extra and behaves exactly as it always has.
  auto clones = stanli::clone_executors(ex, n_chains - 1);
  std::vector<stanli::Executor*> execs{&ex};
  for (auto& c : clones) execs.push_back(c.get());
  // Only retained reductions and chunked row kernels need worker teams.
  // Each executor owns its mutable child state and borrows one persistent
  // per-chain team.
  std::vector<std::unique_ptr<stanli::ReduceExecutionContext>> reduce_teams;
  if (threads_per_chain == 1 && !cm.reduce_sum_notice.empty())
    std::fprintf(stderr, "%s: %s\n", program, cm.reduce_sum_notice.c_str());
  if (threads_per_chain > 1) {
    const long long max_threads =
        static_cast<long long>(std::min(n_threads, n_chains)) *
        (reductions || row_sites || parfor_sites ? threads_per_chain : 1);
    if (parfor_sites > 0) {
      std::fprintf(stderr,
                   "%s: %td retained reductions, %td chunked row "
                   "kernels, %td parallel loops; up to %lld active sampling "
                   "threads\n",
                   program, reductions, row_sites, parfor_sites, max_threads);
    } else {
      std::fprintf(stderr,
                   "%s: %td retained reductions, %td chunked row "
                   "kernels; up to %lld active sampling threads\n",
                   program, reductions, row_sites, max_threads);
    }
    for (const auto& reason : cm.reduce_sum_fallbacks)
      std::fprintf(stderr, "%s: serial reduce_sum: %s\n", program,
                   reason.c_str());
    if (reductions || row_sites || parfor_sites)
      for (auto* executor : execs) {
        reduce_teams.push_back(std::make_unique<stanli::ReduceExecutionContext>(
            threads_per_chain));
        executor->set_reduce_context(reduce_teams.back().get());
      }
  }
  if (threads_auto && parfor_sites > 0 && !stanli::stan_num_threads_pinned()) {
    const int spare = stanli::auto_threads_per_chain(
        std::min(n_threads, n_chains), stanli::performance_cores());
    if (spare > 1) {
      std::fprintf(stderr,
                   "%s: %td parallel loops; up to %d threads per "
                   "chain for loops that measure long enough\n",
                   program, parfor_sites, spare);
      for (auto* executor : execs) {
        reduce_teams.push_back(std::make_unique<stanli::ReduceExecutionContext>(
            spare, stanli::ReduceExecutionContext::ParForOnly{}));
        executor->set_reduce_context(reduce_teams.back().get());
      }
    }
  }
  const bool have_wa = cm.write_array && !cm.write_array->columns.empty();
  const std::string note = stanli::interpreter_warning(cm);
  if (!note.empty()) std::fprintf(stderr, "%s\n", note.c_str());
  // The compiled write_array fixes its columns when it is lowered.
  std::vector<std::string> col_names = stanli::CompiledModel::csv_names(
      have_wa ? cm.write_array->columns : cm.views);
  std::string header;
  if (want_stats)
    header =
        "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,"
        "divergent__,energy__";
  for (const auto& name : col_names) {
    if (!header.empty()) header += ',';
    header += name;
  }
  header += '\n';
  if (to_file) {
    for (size_t c = 0; c < files.size(); ++c) {
      files[c]->write(csv_preamble(inv, cfg.chain_id + (int64_t)c) + header);
      write_config_json(inv, out_paths[c], cfg.chain_id + (int64_t)c);
    }
  } else {
    std::fputs(header.c_str(), stdout);
  }

  std::vector<std::unique_ptr<stanli::Executor>> wa_execs;
  if (have_wa) {
    wa_execs.push_back(
        std::make_unique<stanli::Executor>(std::move(cm.write_array->program)));
  }
  // A large write_array executor is shared: chains take turns with it
  // rather than each holding a copy.
  const bool share_wa =
      have_wa && stanli::share_across_chains(*wa_execs[0], n_chains);
  for (int c = 1; have_wa && !share_wa && c < n_chains; ++c)
    wa_execs.push_back(std::make_unique<stanli::Executor>(*wa_execs[0]));
  std::mutex wa_turn;
  const auto wa_exec = [&](int c) -> stanli::Executor& {
    return *wa_execs[share_wa ? 0 : (size_t)c];
  };
  // Rows before `split` go to `csv`, the rest to `tail`: on stdout every
  // row goes to `csv`; in a file the sampling rows wait in `tail` for the
  // adaptation block.
  struct ChainOutput {
    std::unique_ptr<stanli::tooling::ChainCsv> csv, tail;
    std::vector<double> row;
    size_t errors = 0;
    int64_t stored = 0;
    std::string first_error;
  };
  const int64_t thin = std::max(1, cfg.thin);
  const int64_t warmup_rows =
      cfg.save_warmup ? ((int64_t)cfg.warmup + thin - 1) / thin : 0;
  const int64_t sample_rows = ((int64_t)cfg.samples + thin - 1) / thin;
  const int64_t split =
      to_file ? warmup_rows : std::numeric_limits<int64_t>::max();
  // --summary reads the sampling rows only: saved warmup rows are not
  // draws from the posterior, so they go to the CSV but not to the summary
  // or the diagnostics, as in stansummary and the C API.
  std::vector<double> summary_draws;
  if (want_summary)
    summary_draws.resize((size_t)n_chains * (size_t)sample_rows *
                         col_names.size());
  std::vector<ChainOutput> output((size_t)n_chains);
  for (int c = 0; c < n_chains; ++c) {
    auto& o = output[(size_t)c];
    std::FILE* direct =
        to_file ? files[(size_t)c]->get() : (c == 0 ? stdout : nullptr);
    o.csv = std::make_unique<stanli::tooling::ChainCsv>(direct, digits);
    if (to_file)
      o.tail = std::make_unique<stanli::tooling::ChainCsv>(nullptr, digits);
  }
  const stanli::StoredDrawWriter write = [&](int c, int64_t index,
                                             const double* q,
                                             stanli::WaRng& rng,
                                             const stanli::SamplerRow& stats) {
    auto& o = output[(size_t)c];
    ++o.stored;
    std::unique_lock<std::mutex> turn(wa_turn, std::defer_lock);
    if (share_wa) turn.lock();
    stanli::Executor& model_ex = *execs[(size_t)c];
    bool stream_arena = false;
    try {
      {
        stanli::Executor& out = have_wa ? wa_exec(c) : model_ex;
        std::copy_n(q, out.n_params(), out.params_data());
        out.run_forward_only(stanli::EvalState{&rng});
        // CSV can read a completed graph's values directly. Materialize
        // a row only when a summary also needs to retain those values.
        stream_arena = !want_summary;
        if (!stream_arena) {
          o.row.clear();
          const auto& cols = have_wa ? cm.write_array->columns : cm.views;
          for (const auto& v : cols) {
            const double* p = std::as_const(out).value_ptr(v.slot);
            for (int64_t i = 0; i < v.len; ++i)
              o.row.push_back(p[v.storage_index(i)]);
          }
        }
      }
      if (!stream_arena && o.row.size() != col_names.size())
        throw std::domain_error("write_array changed its output width");
    } catch (const std::domain_error& e) {
      if (o.errors++ == 0) o.first_error = e.what();
      stream_arena = false;
      o.row.assign(col_names.size(), std::numeric_limits<double>::quiet_NaN());
    }
    auto& csv = (index < split ? o.csv : o.tail)->writer();
    if (want_stats)
      for (double value : stats) csv.value(value);
    if (stream_arena) {
      const stanli::Executor& out = have_wa ? wa_exec(c) : model_ex;
      const auto& cols = have_wa ? cm.write_array->columns : cm.views;
      for (const auto& v : cols) {
        const double* p = out.value_ptr(v.slot);
        for (int64_t i = 0; i < v.len; ++i) csv.value(p[v.storage_index(i)]);
      }
    } else {
      for (double value : o.row) csv.value(value);
    }
    csv.end_row();
    if (want_summary && index >= warmup_rows)
      std::copy(o.row.begin(), o.row.end(),
                summary_draws.begin() +
                    ((int64_t)c * sample_rows + index - warmup_rows) *
                        col_names.size());
  };

  // CmdStan's progress lines, on stdout when the draws go to files.
  const int refresh = to_file ? int_arg(a, "output/refresh", 0) : 0;
  const stanli::ChainProgressObserver progress =
      [&](int c, int64_t i, bool warmup, int64_t, int64_t) {
        const int64_t total = (int64_t)cfg.warmup + cfg.samples;
        const int64_t at = (warmup ? 0 : cfg.warmup) + i + 1;
        std::printf("Chain [%d] Iteration: %*lld / %lld [%3d%%]  (%s)\n",
                    cfg.chain_id + c, (int)std::to_string(total).size(),
                    (long long)at, (long long)total,
                    (int)(100.0 * (double)at / (double)total),
                    warmup ? "Warmup" : "Sampling");
        std::fflush(stdout);
      };

  const auto prepared = inv.timings ? Clock::now() : Clock::time_point{};
  cfg.retain_draws = false;  // the callback already writes/retains all output
  auto chain_res = stanli::run_nuts_chains(
      execs, cfg, n_threads, refresh > 0 ? progress : nullptr,
      std::max(refresh, 1), {}, write, inits.empty() ? nullptr : inits.data());
  const auto sampled = inv.timings ? Clock::now() : Clock::time_point{};
  for (size_t c = 0; c < chain_res.size(); ++c) {
    output[c].csv->finish();
    if (output[c].tail) output[c].tail->finish();
    if (!chain_res[c].error.empty())
      throw std::runtime_error("chain " + std::to_string(cfg.chain_id + c) +
                               ": " + chain_res[c].error);
  }
  const int64_t per_chain =
      output.empty() ? 0 : std::max<int64_t>(0, output[0].stored - warmup_rows);
  stanli::SamplerStats stats;
  for (size_t c = 0; c < output.size(); ++c) {
    auto& o = output[c];
    if (to_file) {
      OutputFile& f = *files[c];
      const auto& report = chain_res[c].report;
      f.write(adaptation_comments(cfg, report, digits));
      o.tail->copy_to(f.get());
      f.write(elapsed_comments({{"Warm-up", report.warmup_seconds},
                                {"Sampling", report.sampling_seconds}}));
      f.close();
    } else {
      o.csv->copy_to(stdout);
    }
    if (o.errors)
      std::fprintf(stderr,
                   "%s: chain %zu: %zu of %zu draws could not produce "
                   "generated quantities, written as nan: %s\n",
                   program, cfg.chain_id + c, o.errors, (size_t)o.stored,
                   o.first_error.c_str());
    if (want_summary) {
      const auto& rows = chain_res[c].stats.rows;
      const size_t skip = std::min(rows.size(), (size_t)warmup_rows);
      stats.rows.insert(stats.rows.end(), rows.begin() + (std::ptrdiff_t)skip,
                        rows.end());
    }
  }

  if (want_summary && per_chain > 0) {
    // The draws were concatenated chain by chain above, which is
    // already the chain-major packing the diagnostics read.
    stanli::DrawSet ds{summary_draws.data(), (int64_t)chain_res.size(),
                       per_chain, (int64_t)col_names.size()};
    const auto sm = stanli::summarize(ds, col_names);
    if (inv.print_summary)
      std::fprintf(stderr, "\n%s\n", stanli::format_summary(sm).c_str());
    std::vector<double> flat_stats;
    flat_stats.reserve(stats.rows.size() * stanli::N_SAMPLER_COLS);
    for (const auto& r : stats.rows)
      flat_stats.insert(flat_stats.end(), r.begin(), r.end());
    const auto fd = stanli::diagnose(ds, sm, flat_stats.data(), cfg.max_depth);
    std::fprintf(stderr, "%s", stanli::format_diagnostics(fd).c_str());
  }
  // Gradient evaluations = leapfrog steps + init probes, summed over the
  // chains, each of which counts on its own executor. Reported so a
  // sampling-time comparison can be split into "cost per gradient" and
  // "how many gradients the sampler asked for", which are different
  // claims and can move in opposite directions.
  long long grad_evals = 0;
  for (const auto* e : execs) grad_evals += (long long)e->n_grad_evals();
  std::fprintf(stderr, "%s: %lld gradient evaluations\n", program, grad_evals);
  if (inv.timings) {
    // Generated quantities and CSV formatting now run during sampling.
    // Output time covers ordered spool copying and the final flush.
    std::fflush(stdout);
    const auto written = Clock::now();
    const auto seconds = [](auto duration) {
      return std::chrono::duration<double>(duration).count();
    };
    const double prep_s = seconds(prepared - timing_start),
                 sample_s = seconds(sampled - prepared),
                 output_s = seconds(written - sampled);
    if (inv.timings_json.empty()) {
      std::fprintf(stderr,
                   "%s: timings prep_s=%.9g sample_s=%.9g output_s=%.9g\n",
                   program, prep_s, sample_s, output_s);
    } else {
      OutputFile f(inv.timings_json);
      f.write(
          fmt::format("{{\"prep_s\": {:.17g}, \"sample_s\": {:.17g}, "
                      "\"output_s\": {:.17g}}}\n",
                      prep_s, sample_s, output_s));
      f.close();
    }
  }
  return 0;
}

}  // namespace stanli::cli
