// NUTS, the default method, driven through the public C API streaming path.
// Each chain writes its rows as it stores them: to stdout, chain after chain,
// as stanli_run always has, or to the chain's own CmdStan CSV file.
//
// A file needs the step size and inverse metric between the saved warmup
// rows and the sampling rows, and those are known only when the chain
// finishes. So the sampling rows go to a temporary spool, and are copied
// after the adaptation block once the chain is done.
#include "../../runtime/src/data_document.hpp"
#include "../chain_csv.hpp"
#include "cmdstan_csv.hpp"
#include "run.hpp"

#include <stanli/capi.h>
#include <stanli/diagnose.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli::cli {

namespace {

constexpr size_t kErrLen = 4096;
const std::string kSample = "method/sample";
const std::string kAdapt = kSample + "/adapt";
const std::string kHmc = kSample + "/algorithm/hmc";

struct ModelHandle {
  stanli_model* m = nullptr;
  ModelHandle() = default;
  ModelHandle(const ModelHandle&) = delete;
  ModelHandle& operator=(const ModelHandle&) = delete;
  ~ModelHandle() { stanli_model_free(m); }
};

struct ParsedNutsOpts {
  stanli_sample_opts sample;
  stanli_metric_opts metric;
  stanli_adapt_opts adapt;
};

ParsedNutsOpts nuts_opts(const Arguments& a) {
  ParsedNutsOpts out;
  stanli_sample_opts_init(&out.sample);
  stanli_metric_opts_init(&out.metric);
  stanli_adapt_opts_init(&out.adapt);

  out.sample.seed = seed_of(a);
  out.sample.chains = int_arg(a, kSample + "/num_chains", 1);
  out.sample.chain_id = first_chain_id(a, out.sample.chains);
  out.sample.warmup = int_arg(a, kSample + "/num_warmup", 0);
  out.sample.samples = int_arg(a, kSample + "/num_samples", 0);
  out.sample.thin = int_arg(a, kSample + "/thin", 1);
  out.sample.save_warmup = a.flag(kSample + "/save_warmup") ? 1 : 0;
  out.sample.delta = a.real(kAdapt + "/delta");
  out.sample.max_depth = int_arg(a, kHmc + "/engine/nuts/max_depth", 1);

  out.adapt.gamma = a.real(kAdapt + "/gamma");
  out.adapt.kappa = a.real(kAdapt + "/kappa");
  out.adapt.t0 = a.real(kAdapt + "/t0");
  out.adapt.init_buffer = int_arg(a, kAdapt + "/init_buffer", 0);
  out.adapt.term_buffer = int_arg(a, kAdapt + "/term_buffer", 0);
  out.adapt.window = int_arg(a, kAdapt + "/window", 1);
  out.adapt.stepsize_jitter = a.real(kHmc + "/stepsize_jitter");

  const std::string& metric = a.text(kHmc + "/metric");
  out.metric.metric = metric == "unit_e"    ? STANLI_METRIC_UNIT
                      : metric == "dense_e" ? STANLI_METRIC_DENSE
                                            : STANLI_METRIC_DIAG;
  out.metric.step_size = a.real(kHmc + "/stepsize");
  out.metric.adapt_engaged = a.flag(kAdapt + "/engaged") ? 1 : 0;

  require(out.metric.step_size > 0, "stepsize must be a number > 0");
  require(out.adapt.stepsize_jitter >= 0 && out.adapt.stepsize_jitter <= 1,
          "stepsize_jitter must be a number from 0 to 1");
  require(out.sample.delta > 0 && out.sample.delta < 1,
          "adapt delta must be a number > 0 and < 1");
  require(out.adapt.gamma > 0, "adapt gamma must be a number > 0");
  require(out.adapt.kappa > 0, "adapt kappa must be a number > 0");
  require(out.adapt.t0 > 0, "adapt t0 must be a number > 0");

  std::string init_file;
  init_radius_of(a, out.sample.init_radius, init_file);

  char err[512] = {0};
  if (stanli_adapt_opts_check(&out.adapt, err, sizeof err) != 0)
    throw UsageError(err);
  // Check the remaining shared sample fields with the C API's wording.
  stanli_sample_opts shared = out.sample;
  shared.delta = 0.8;
  if (stanli_sample_opts_check(&shared, err, sizeof err) != 0)
    throw UsageError(err);
  return out;
}

// metric_file: CmdStan's {"inv_metric": [...]}, a vector for diag_e and a
// matrix for dense_e. Uses parse_data_document so metadata fields such as
// "metric_type" are ignored without pulling in a second RapidJSON parser.
std::vector<double> read_metric_file(const std::string& path, int metric) {
  const stanli_rapidjson::Document doc =
      stanli::parse_data_document(read_text_file(path));
  if (!doc.IsObject())
    throw std::runtime_error(path + ": metric file must be a JSON object");
  const auto it = doc.FindMember("inv_metric");
  if (it == doc.MemberEnd() || !it->value.IsArray())
    throw std::runtime_error(path + ": missing inv_metric array");
  std::vector<double> out;
  for (const auto& entry : it->value.GetArray()) {
    if (metric == STANLI_METRIC_DENSE) {
      if (!entry.IsArray())
        throw std::runtime_error(path + ": inv_metric rows must be arrays");
      for (const auto& v : entry.GetArray()) {
        if (!v.IsNumber())
          throw std::runtime_error(path +
                                   ": inv_metric entries must be numbers");
        out.push_back(v.GetDouble());
      }
    } else {
      if (!entry.IsNumber())
        throw std::runtime_error(path + ": inv_metric entries must be numbers");
      out.push_back(entry.GetDouble());
    }
  }
  return out;
}

// CmdStan's adaptation block, which follows the saved warmup rows.
std::string adaptation_comments(int metric, double step_size,
                                const double* inv_metric, size_t metric_len,
                                int digits) {
  // CmdStan writes this line even when adaptation was off.
  std::string out = "# Adaptation terminated\n";
  out += "# Step size = " + format_number(step_size, digits) + "\n";
  const auto row = [&](size_t begin, size_t n) {
    std::string line = "# ";
    for (size_t i = 0; i < n; ++i)
      line += (i ? ", " : "") + format_number(inv_metric[begin + i], digits);
    return line + "\n";
  };
  if (metric == STANLI_METRIC_UNIT) {
    out += "# No free parameters for unit metric\n";
  } else if (metric == STANLI_METRIC_DIAG) {
    out += "# Diagonal elements of inverse mass matrix:\n" + row(0, metric_len);
  } else {
    out += "# Elements of inverse mass matrix:\n";
    size_t n = 0;
    while (n * n < metric_len) ++n;
    for (size_t r = 0; r < n; ++r) out += row(r * n, n);
  }
  return out;
}

void print_progress(int32_t chain_id, int64_t at, int64_t total, int32_t warmup,
                    int64_t, int64_t, void*) {
  std::printf("Chain [%d] Iteration: %*lld / %lld [%3d%%]  (%s)\n", chain_id,
              (int)std::to_string(total).size(), (long long)at,
              (long long)total, (int)(100.0 * (double)at / (double)total),
              warmup ? "Warmup" : "Sampling");
  std::fflush(stdout);
}

struct StreamState {
  struct ChainOutput {
    std::unique_ptr<stanli::tooling::ChainCsv> csv, tail;
    size_t errors = 0;
    int64_t stored = 0;
    std::string first_error;
  };
  std::vector<ChainOutput> output;
  bool want_stats = false;
  bool want_summary = false;
  int64_t warmup_rows = 0;
  int64_t sample_rows = 0;
  int64_t split = 0;
  size_t n_cols = 0;
  std::vector<double> summary_draws;
  std::vector<double> summary_stats;

  static void on_draw(int32_t c, int64_t index, const double*,
                      const double* stats, const double* wa_values,
                      int64_t n_wa, const char* wa_error, void* user) {
    auto* self = static_cast<StreamState*>(user);
    auto& o = self->output[(size_t)c];
    ++o.stored;
    if (wa_error != nullptr && o.errors++ == 0) o.first_error = wa_error;
    auto& csv = (index < self->split ? o.csv : o.tail)->writer();
    if (self->want_stats)
      for (int j = 0; j < STANLI_N_SAMPLER_COLS; ++j) csv.value(stats[j]);
    for (int64_t i = 0; i < n_wa; ++i) csv.value(wa_values[i]);
    csv.end_row();
    if (self->want_summary && index >= self->warmup_rows) {
      const size_t slot = (size_t)c * (size_t)self->sample_rows +
                          (size_t)(index - self->warmup_rows);
      if (self->n_cols > 0)
        std::copy_n(wa_values, self->n_cols,
                    self->summary_draws.data() + slot * self->n_cols);
      std::copy_n(stats, STANLI_N_SAMPLER_COLS,
                  self->summary_stats.data() + slot * STANLI_N_SAMPLER_COLS);
    }
  }
};

}  // namespace

int run_nuts(const Invocation& inv) {
  const Arguments& a = inv.args;
  const char* const program = inv.program.c_str();
  ParsedNutsOpts parsed = nuts_opts(a);
  auto& opts = parsed.sample;
  auto& metric = parsed.metric;
  auto& adapt = parsed.adapt;
  const int n_chains = opts.chains;

  const bool to_file = inv.to_file();
  const bool want_stats = to_file || inv.sampler_stats;
  const bool want_summary = inv.print_summary || inv.print_diagnostics;
  const int digits = output_digits(a);
  // 0 means "one thread per chain", resolved once n_chains is known.
  int n_threads = int_arg(a, "num_threads", 0);
  const bool threads_asked = a.given("num_threads");
  const int threads_per_chain = int_arg(a, "threads_per_chain", 0);
  if (threads_per_chain > 1 && !stanli_thread_safe())
    throw UsageError("within-chain threading requires a TLS-safe native build");
  if (n_threads <= 0) n_threads = n_chains;
  if (!stanli_thread_safe()) {
    if (threads_asked && n_threads > 1)
      std::fprintf(stderr,
                   "%s: --num-threads %d ignored; this build is "
                   "single-threaded (stan-math's autodiff stack is not "
                   "thread-local without STAN_THREADS)\n",
                   program, n_threads);
    n_threads = 1;
  }
  opts.num_threads = n_threads;

  std::vector<double> one_inv_metric;
  std::vector<double> chain_inv_metric;
  const std::string& metric_file = a.text(kHmc + "/metric_file");
  if (!metric_file.empty()) {
    require(metric.metric != STANLI_METRIC_UNIT,
            "metric_file does not apply to metric=unit_e");
    one_inv_metric = read_metric_file(metric_file, metric.metric);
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
  const std::string data_json = read_data_json(a);
  stanli_model_opts mopts;
  stanli_model_opts_init(&mopts);
  mopts.seed = opts.seed;
  mopts.threads_per_chain = threads_per_chain;
  char err[kErrLen] = {0};
  ModelHandle model;
  model.m = stanli_model_new_with_opts(mir.c_str(), data_json.c_str(), &mopts,
                                       err, sizeof err);
  if (!model.m) throw std::runtime_error(err);

  const int64_t n_params = stanli_n_unconstrained(model.m);
  const size_t metric_size =
      metric.metric == STANLI_METRIC_UNIT
          ? 0
          : (size_t)(metric.metric == STANLI_METRIC_DENSE ? n_params * n_params
                                                          : n_params);
  if (!metric_file.empty()) {
    if (one_inv_metric.size() != metric_size)
      throw std::runtime_error(
          metric_file + " holds " + std::to_string(one_inv_metric.size()) +
          " inverse metric values; this model needs " +
          std::to_string(metric_size) +
          (metric.metric == STANLI_METRIC_DENSE ? " (a square matrix)" : ""));
    chain_inv_metric.reserve((size_t)n_chains * one_inv_metric.size());
    for (int c = 0; c < n_chains; ++c)
      chain_inv_metric.insert(chain_inv_metric.end(), one_inv_metric.begin(),
                              one_inv_metric.end());
    metric.inv_metric = chain_inv_metric.data();
  }

  std::vector<double> inits;
  if (!init_file.empty()) {
    // Constrained values, unconstrained once and shared by every chain.
    std::vector<double> q((size_t)n_params);
    if (stanli_unconstrain_inits(model.m, read_text_file(init_file).c_str(),
                                 nullptr, 0, q.data(), (size_t)n_params, err,
                                 sizeof err) != 0)
      throw std::runtime_error(err);
    for (int c = 0; c < n_chains; ++c)
      inits.insert(inits.end(), q.begin(), q.end());
    opts.inits = inits.data();
  }

  std::vector<std::unique_ptr<OutputFile>> files;
  if (to_file)
    for (int c = 0; c < n_chains; ++c)
      files.push_back(std::make_unique<OutputFile>(out_paths[(size_t)c]));

  stanli_model_threading_info tinfo;
  stanli_model_threading_info_init(&tinfo);
  stanli_model_get_threading_info(model.m, &tinfo);
  if (tinfo.threads_per_chain == 1 && tinfo.reduce_sum_notice != nullptr &&
      *tinfo.reduce_sum_notice)
    std::fprintf(stderr, "%s: %s\n", program, tinfo.reduce_sum_notice);
  if (tinfo.threads_per_chain > 1) {
    const long long max_threads =
        static_cast<long long>(std::min(n_threads, n_chains)) *
        (tinfo.reduce_sum_count || tinfo.row_chunk_count || tinfo.parfor_count
             ? tinfo.threads_per_chain
             : 1);
    if (tinfo.parfor_count > 0) {
      std::fprintf(stderr,
                   "%s: %lld retained reductions, %lld chunked row "
                   "kernels, %lld parallel loops; up to %lld active sampling "
                   "threads\n",
                   program, (long long)tinfo.reduce_sum_count,
                   (long long)tinfo.row_chunk_count,
                   (long long)tinfo.parfor_count, max_threads);
    } else {
      std::fprintf(stderr,
                   "%s: %lld retained reductions, %lld chunked row "
                   "kernels; up to %lld active sampling threads\n",
                   program, (long long)tinfo.reduce_sum_count,
                   (long long)tinfo.row_chunk_count, max_threads);
    }
    const int64_t n_fallbacks = stanli_n_reduce_sum_fallbacks(model.m);
    for (int64_t i = 0; i < n_fallbacks; ++i)
      std::fprintf(stderr, "%s: serial reduce_sum: %s\n", program,
                   stanli_reduce_sum_fallback(model.m, i));
  }
  if (tinfo.threads_auto && tinfo.parfor_count > 0 &&
      !tinfo.stan_num_threads_pinned && stanli_thread_safe()) {
    const int spare =
        stanli_auto_threads_per_chain(std::min(n_threads, n_chains));
    if (spare > 1) {
      std::fprintf(stderr,
                   "%s: %lld parallel loops; up to %d threads per "
                   "chain for loops that measure long enough\n",
                   program, (long long)tinfo.parfor_count, spare);
    }
  }

  const int64_t n_cols = stanli_n_output_columns(model.m);
  std::vector<std::string> col_names;
  col_names.reserve((size_t)n_cols);
  for (int64_t i = 0; i < n_cols; ++i)
    col_names.push_back(stanli_output_column_name(model.m, i));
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
      files[c]->write(csv_preamble(inv, opts.chain_id + (int64_t)c) + header);
      write_config_json(inv, out_paths[c], opts.chain_id + (int64_t)c);
    }
  } else {
    std::fputs(header.c_str(), stdout);
  }

  // Rows before `split` go to `csv`, the rest to `tail`: on stdout every
  // row goes to `csv`; in a file the sampling rows wait in `tail` for the
  // adaptation block.
  const int64_t thin = std::max(1, opts.thin);
  const int64_t warmup_rows =
      opts.save_warmup ? ((int64_t)opts.warmup + thin - 1) / thin : 0;
  const int64_t sample_rows = ((int64_t)opts.samples + thin - 1) / thin;
  StreamState stream;
  stream.want_stats = want_stats;
  stream.want_summary = want_summary;
  stream.warmup_rows = warmup_rows;
  stream.sample_rows = sample_rows;
  stream.split = to_file ? warmup_rows : std::numeric_limits<int64_t>::max();
  stream.n_cols = col_names.size();
  // --summary reads the sampling rows only: saved warmup rows are not
  // draws from the posterior, so they go to the CSV but not to the summary
  // or the diagnostics, as in stansummary and the C API.
  if (want_summary) {
    stream.summary_draws.resize((size_t)n_chains * (size_t)sample_rows *
                                col_names.size());
    stream.summary_stats.resize((size_t)n_chains * (size_t)sample_rows *
                                STANLI_N_SAMPLER_COLS);
  }
  stream.output.resize((size_t)n_chains);
  for (int c = 0; c < n_chains; ++c) {
    auto& o = stream.output[(size_t)c];
    std::FILE* direct =
        to_file ? files[(size_t)c]->get() : (c == 0 ? stdout : nullptr);
    o.csv = std::make_unique<stanli::tooling::ChainCsv>(direct, digits);
    if (to_file)
      o.tail = std::make_unique<stanli::tooling::ChainCsv>(nullptr, digits);
  }

  std::vector<double> adapted_step_size((size_t)n_chains);
  std::vector<double> adapted_inv_metric((size_t)n_chains * metric_size);
  metric.adapted_step_size = adapted_step_size.data();
  metric.adapted_inv_metric =
      metric_size > 0 ? adapted_inv_metric.data() : nullptr;

  std::vector<stanli_sample_report> reports((size_t)n_chains);
  for (auto& r : reports) stanli_sample_report_init(&r);
  const int refresh = to_file ? int_arg(a, "output/refresh", 0) : 0;

  opts.refresh = refresh;
  opts.compute_values = 1;
  opts.log_messages = 0;
  opts.allow_relaxed = 1;
  stanli_run_callbacks cb;
  stanli_run_callbacks_init(&cb);
  cb.draw = &StreamState::on_draw;
  cb.draw_user = &stream;
  cb.progress = refresh > 0 ? &print_progress : nullptr;

  const auto prepared = inv.timings ? Clock::now() : Clock::time_point{};
  const int rc =
      stanli_sample(model.m, &opts, &metric, &adapt, nullptr, nullptr, nullptr,
                    &cb, reports.data(), err, sizeof err);
  const auto sampled = inv.timings ? Clock::now() : Clock::time_point{};

  for (size_t c = 0; c < stream.output.size(); ++c) {
    stream.output[c].csv->finish();
    if (stream.output[c].tail) stream.output[c].tail->finish();
  }
  if (rc != 0) throw std::runtime_error(err);

  const int64_t per_chain =
      stream.output.empty()
          ? 0
          : std::max<int64_t>(0, stream.output[0].stored - warmup_rows);
  for (size_t c = 0; c < stream.output.size(); ++c) {
    auto& o = stream.output[c];
    if (to_file) {
      OutputFile& f = *files[c];
      const double* inv_m = metric_size > 0
                                ? adapted_inv_metric.data() + c * metric_size
                                : nullptr;
      f.write(adaptation_comments(metric.metric, adapted_step_size[c], inv_m,
                                  metric_size, digits));
      o.tail->copy_to(f.get());
      f.write(elapsed_comments({{"Warm-up", reports[c].warmup_seconds},
                                {"Sampling", reports[c].sampling_seconds}}));
      f.close();
    } else {
      o.csv->copy_to(stdout);
    }
    if (o.errors)
      std::fprintf(stderr,
                   "%s: chain %zu: %zu of %zu draws could not produce "
                   "generated quantities, written as nan: %s\n",
                   program, (size_t)opts.chain_id + c, o.errors,
                   (size_t)o.stored, o.first_error.c_str());
  }

  if (want_summary && per_chain > 0) {
    stanli::DrawSet ds{stream.summary_draws.data(), (int64_t)n_chains,
                       per_chain, (int64_t)col_names.size()};
    const auto sm = stanli::summarize(ds, col_names);
    if (inv.print_summary)
      std::fprintf(stderr, "\n%s\n", stanli::format_summary(sm).c_str());
    const auto fd =
        stanli::diagnose(ds, sm, stream.summary_stats.data(), opts.max_depth);
    std::fprintf(stderr, "%s", stanli::format_diagnostics(fd).c_str());
  }
  long long grad_evals = 0;
  double setup_s = 0.0;
  for (const auto& r : reports) {
    grad_evals += (long long)r.n_grad_evals;
    setup_s = std::max(setup_s, r.setup_seconds);
  }
  std::fprintf(stderr, "%s: %lld gradient evaluations\n", program, grad_evals);
  if (inv.timings) {
    std::fflush(stdout);
    const auto written = Clock::now();
    const auto seconds = [](auto duration) {
      return std::chrono::duration<double>(duration).count();
    };
    const double prep_s = seconds(prepared - timing_start) + setup_s,
                 sample_s =
                     std::max(0.0, seconds(sampled - prepared) - setup_s),
                 output_s = seconds(written - sampled);
    if (inv.timings_json.empty()) {
      std::fprintf(stderr,
                   "%s: timings prep_s=%.9g sample_s=%.9g output_s=%.9g\n",
                   program, prep_s, sample_s, output_s);
    } else {
      const auto fmt17 = [](double v) {
        char buf[64];
        const int n = tooling::format_c_locale_g(buf, sizeof buf, 17, v);
        if (n < 0 || static_cast<size_t>(n) >= sizeof buf)
          throw std::runtime_error("timings JSON formatting failed");
        return std::string(buf, static_cast<size_t>(n));
      };
      OutputFile f(inv.timings_json);
      f.write("{\"prep_s\": " + fmt17(prep_s) + ", \"sample_s\": " +
              fmt17(sample_s) + ", \"output_s\": " + fmt17(output_s) + "}\n");
      f.close();
    }
  }
  return 0;
}

}  // namespace stanli::cli
