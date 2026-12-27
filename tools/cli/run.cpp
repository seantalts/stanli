#include "run.hpp"

#include "../stanc_embedded.hpp"
#include "cmdstan_csv.hpp"

#include <stanli/diagnose.hpp>

#include <vector>
#include <string>
#include <stdexcept>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <system_error>

namespace stanli::cli {

[[noreturn]] [[gnu::noinline, gnu::cold]] void throw_usage(
    const std::string& msg) {
  throw UsageError(msg);
}

[[noreturn]] [[gnu::noinline, gnu::cold]] void throw_runtime(
    const std::string& msg) {
  throw std::runtime_error(msg);
}

[[noreturn]] [[gnu::noinline, gnu::cold]] void throw_bad_int_arg(
    const std::string& path, int64_t min, int64_t max, int64_t v) {
  const size_t slash = path.rfind('/');
  const std::string name =
      slash == std::string::npos ? path : path.substr(slash + 1);
  throw UsageError(name + " must be an integer from " + std::to_string(min) +
                   " to " + std::to_string(max) + ", not " + std::to_string(v));
}

void require(bool ok, const std::string& message) {
  if (!ok) throw_usage(message);
}

uint32_t seed_of(const Arguments& args) {
  const int64_t seed = args.integer("random/seed");
  // parse_command_line has already replaced -1 with the clock seed.
  require(seed >= 0 && seed <= (int64_t)std::numeric_limits<uint32_t>::max(),
          "seed must be an integer from 0 to 4294967295, or -1 for a seed "
          "from the clock");
  return (uint32_t)seed;
}

int chain_id_of(const Arguments& args) {
  const int64_t id = args.integer("id");
  require(id >= 0 && id <= std::numeric_limits<int>::max(),
          "id must be an integer >= 0");
  return (int)id;
}

int int_arg(const Arguments& args, const std::string& path, int64_t min) {
  const int64_t v = args.integer(path);
  const int64_t max = std::numeric_limits<int>::max();
  if (v < min || v > max) throw_bad_int_arg(path, min, max, v);
  return (int)v;
}

int first_chain_id(const Arguments& args, int n_chains) {
  const int id = chain_id_of(args);
  require((int64_t)id + n_chains - 1 <= std::numeric_limits<int>::max(),
          "id + num_chains - 1 must not exceed 2147483647");
  return id;
}

namespace {

namespace fs = std::filesystem;

// The path made absolute, with symbolic links and ".." resolved as far as
// the path exists.
fs::path normalized(const std::string& path) {
  std::error_code ec;
  fs::path p = fs::absolute(path, ec);
  if (ec) p = fs::path(path);
  const fs::path resolved = fs::weakly_canonical(p, ec);
  return ec ? p.lexically_normal() : resolved;
}

bool same_file(const std::string& a, const std::string& b) {
  std::error_code ec;
  if (fs::exists(a, ec) && fs::exists(b, ec)) {
    const bool same = fs::equivalent(a, b, ec);
    if (!ec) return same;
  }
  return normalized(a) == normalized(b);
}

// Every file the run reads, whichever method uses it.
std::vector<std::string> input_files(const Invocation& inv) {
  const Arguments& a = inv.args;
  std::vector<std::string> out{inv.model};
  for (const char* path :
       {"data/file", "method/sample/algorithm/hmc/metric_file",
        "method/laplace/mode"})
    if (!a.text(path).empty()) out.push_back(a.text(path));
  double radius = 0;
  if (!parse_real(a.text("init"), radius)) out.push_back(a.text("init"));
  if (!inv.compiler.empty()) out.push_back(inv.compiler);
  const std::string& fitted =
      a.text("method/generate_quantities/fitted_params");
  if (a.method() == "generate_quantities" && !fitted.empty()) {
    const int n = int_arg(a, "method/generate_quantities/num_chains", 1);
    const int id = first_chain_id(a, n);
    for (int c = 0; c < n; ++c) out.push_back(chain_file(fitted, id + c, n));
  }
  return out;
}

}  // namespace

[[noreturn]] [[gnu::noinline, gnu::cold]] void throw_output_collision(
    const std::string& file, const std::string& other) {
  throw UsageError("the output file " + file +
                   " collides with another output of this run (" + other + ")");
}

[[noreturn]] [[gnu::noinline, gnu::cold]] void throw_output_is_input(
    const std::string& file, const std::string& input) {
  throw UsageError("the output file " + file +
                   " is also an input of this run (" + input +
                   "); writing it would destroy the input before it is read");
}

[[noreturn]] [[gnu::noinline, gnu::cold]] void throw_bad_output_dir(
    const std::string& file, const fs::path& dir) {
  throw std::runtime_error("cannot write " + file + ": " + dir.string() +
                           " is not a directory");
}

[[gnu::cold]] std::vector<std::string> planned_outputs(const Invocation& inv,
                                                       int n_chains) {
  std::vector<std::string> out;
  if (inv.to_file()) {
    const int id = first_chain_id(inv.args, n_chains);
    for (int c = 0; c < n_chains; ++c)
      out.push_back(chain_file(inv.args.text("output/file"), id + c, n_chains));
  }
  if (!inv.timings_json.empty()) out.push_back(inv.timings_json);
  // The config JSON beside each CSV file is an output too.
  std::vector<std::string> written = out;
  if (inv.to_file() && inv.args.flag("output/save_cmdstan_config"))
    for (int c = 0; c < n_chains; ++c)
      written.push_back(config_json_path(out[(size_t)c]));
  const std::vector<std::string> inputs = input_files(inv);
  for (size_t i = 0; i < written.size(); ++i) {
    const auto& file = written[i];
    for (size_t j = 0; j < i; ++j)
      if (same_file(file, written[j])) throw_output_collision(file, written[j]);
    for (const auto& input : inputs)
      if (same_file(file, input)) throw_output_is_input(file, input);
    std::error_code ec;
    const fs::path dir = normalized(file).parent_path();
    if (!fs::is_directory(dir, ec)) throw_bad_output_dir(file, dir);
  }
  return out;
}

[[gnu::cold]] bool init_radius_of(const Arguments& args, double& radius,
                                  std::string& file) {
  const std::string& init = args.text("init");
  double r = 0;
  if (parse_real(init, r)) {
    require(r >= 0, "init must be a radius >= 0 or a JSON file");
    radius = r;
    return true;
  }
  if (!std::ifstream(init))
    throw UsageError("init=" + init +
                     " is neither a radius nor a readable JSON file");
  file = init;
  return false;
}

[[gnu::cold]] std::string compile_model_source(const Invocation& inv) {
  // Every method compiles the model once its arguments have passed their
  // checks, so this is where a run starts. Without a header on stdout,
  // stderr is the one place a seed from the clock can show.
  if (inv.seed_from_clock && !inv.to_file())
    std::fprintf(stderr, "%s: seed=%s, from the clock\n", inv.program.c_str(),
                 inv.args.text("random/seed").c_str());
  // Portable MIR, as stanli-compile writes it, needs no compiler.
  {
    std::ifstream in(inv.model, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + inv.model);
    char magic[8] = {0};
    in.read(magic, sizeof magic);
    if (in.gcount() == (std::streamsize)sizeof magic &&
        std::string(magic, 6) == "STANLI" &&
        std::isdigit((unsigned char)magic[6]) && magic[7] == ':')
      return read_text_file(inv.model);
  }
  const std::string mir = tooling::compile_source(inv.compiler, inv.model);
  if (mir.empty())
    throw std::runtime_error("the Stan compiler exited without output");
  return mir;
}

int run_model(const Invocation& inv) {
  const Arguments& a = inv.args;
  int_arg(a, "output/refresh", 0);
  int_arg(a, "num_threads", 0);
  require(a.integer("threads_per_chain") >= 0,
          "--threads-per-chain must be positive, or 0 for auto");
  int_arg(a, "threads_per_chain", 0);
  const int64_t sig_figs = a.integer("output/sig_figs");
  require(sig_figs == -1 || (sig_figs >= 1 && sig_figs <= 18),
          "sig_figs must be -1 (every digit) or an integer from 1 to 18");
  if (a.method() == "sample" && a.text("method/sample/algorithm") == "hmc")
    return run_nuts(inv);
  require(!inv.timings, "--timings and --timings-json apply to NUTS sampling");
  require(!inv.sampler_stats || a.method() == "sample",
          "--sampler-stats applies to method sample");
  return run_other_method(inv);
}

namespace {

// The draws of several CSV files of one run, chain-major, with the saved
// warmup rows dropped.
struct Chains {
  std::vector<std::string> names;
  std::vector<double> draws;
  int64_t n_chains = 0, n_draws = 0;
  int max_depth = 10;
};

[[noreturn]] [[gnu::noinline, gnu::cold]] void throw_diff_draws(
    const std::string& file, int64_t got, const std::string& first,
    int64_t expected) {
  throw std::runtime_error(file + " has " + std::to_string(got) +
                           " draws, but " + first + " has " +
                           std::to_string(expected));
}

[[gnu::cold]] Chains read_chains(const std::vector<std::string>& files) {
  Chains out;
  for (const auto& file : files) {
    const CsvDraws csv = read_cmdstan_csv(file);
    if (out.n_chains == 0) {
      out.names = csv.names;
      out.n_draws = csv.n_draws();
      int64_t depth = 10;
      if (parse_int(csv.config_value("max_depth", "10"), depth))
        out.max_depth = (int)depth;
    } else if (csv.names != out.names) {
      throw_runtime(file + " has different columns from " + files[0]);
    } else if (csv.n_draws() != out.n_draws) {
      throw_diff_draws(file, csv.n_draws(), files[0], out.n_draws);
    }
    out.draws.insert(out.draws.end(), csv.row(csv.n_warmup),
                     csv.row(csv.n_rows()));
    ++out.n_chains;
  }
  if (out.n_draws < 1) throw_runtime(files[0] + " has no draws");
  return out;
}

// The seven NUTS columns, when the CSV has all of them, chain-major as
// diagnose() reads them; empty otherwise.
std::vector<double> sampler_columns(const Chains& c) {
  std::vector<int64_t> at;
  for (const char* name : {"lp__", "accept_stat__", "stepsize__", "treedepth__",
                           "n_leapfrog__", "divergent__", "energy__"}) {
    int64_t found = -1;
    for (size_t j = 0; j < c.names.size(); ++j)
      if (c.names[j] == name) found = (int64_t)j;
    if (found < 0) return {};
    at.push_back(found);
  }
  const int64_t rows = c.n_chains * c.n_draws;
  std::vector<double> out;
  out.reserve((size_t)(rows * stanli::N_SAMPLER_COLS));
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t j : at)
      out.push_back(c.draws[(size_t)(r * c.names.size() + j)]);
  return out;
}

// The model's own columns: everything but the sampler's `__` columns.
Chains parameters_only(const Chains& c) {
  Chains out = c;
  out.names.clear();
  out.draws.clear();
  std::vector<size_t> keep;
  for (size_t j = 0; j < c.names.size(); ++j) {
    const std::string& n = c.names[j];
    if (n.size() < 2 || n.compare(n.size() - 2, 2, "__") != 0) {
      keep.push_back(j);
      out.names.push_back(n);
    }
  }
  for (int64_t r = 0; r < c.n_chains * c.n_draws; ++r)
    for (size_t j : keep) out.draws.push_back(c.draws[r * c.names.size() + j]);
  return out;
}

}  // namespace

[[gnu::cold]] int run_summary(const Invocation& inv) {
  for (const auto& file : inv.csv_files)
    if (!inv.summary_csv.empty() && same_file(inv.summary_csv, file))
      throw UsageError("--csv-file " + inv.summary_csv +
                       " is also one of the CSV files to summarize");
  const Chains c = read_chains(inv.csv_files);
  const stanli::DrawSet ds{c.draws.data(), c.n_chains, c.n_draws,
                           (int64_t)c.names.size()};
  std::vector<double> probs;
  for (double p : inv.percentiles) probs.push_back(p / 100.0);
  const auto sm = stanli::summarize(ds, c.names, probs);
  stanli::SummaryFormat format;
  format.sig_figs = inv.summary_sig_figs;
  format.percentiles = inv.percentiles;
  std::printf("%lld chains, %lld draws each\n\n%s", (long long)c.n_chains,
              (long long)c.n_draws,
              stanli::format_summary_with(sm, format).c_str());
  if (!inv.summary_csv.empty()) {
    OutputFile f(inv.summary_csv);
    const int digits = inv.summary_sig_figs > 0 ? inv.summary_sig_figs : 17;
    std::string line = "name,Mean,MCSE,StdDev";
    std::vector<double> percentiles = inv.percentiles;
    if (percentiles.empty()) percentiles = {5, 50, 95};
    for (double p : percentiles) line += "," + format_number(p, 6) + "%";
    f.write(line + ",ESS_bulk,ESS_tail,R_hat\n");
    for (const auto& s : sm) {
      std::vector<double> q = inv.percentiles.empty()
                                  ? std::vector<double>{s.q5, s.q50, s.q95}
                                  : s.quantiles;
      line = "\"" + s.name + "\"";
      for (double v : {s.mean, s.mcse_mean, s.sd})
        line += "," + format_number(v, digits);
      for (double v : q) line += "," + format_number(v, digits);
      for (double v : {s.ess_bulk, s.ess_tail, s.rhat})
        line += "," + format_number(v, digits);
      f.write(line + "\n");
    }
    f.close();
  }
  return 0;
}

[[gnu::cold]] int run_diagnose(const Invocation& inv) {
  const Chains all = read_chains(inv.csv_files);
  const std::vector<double> stats = sampler_columns(all);
  const Chains c = parameters_only(all);
  const stanli::DrawSet ds{c.draws.data(), c.n_chains, c.n_draws,
                           (int64_t)c.names.size()};
  const auto fd = stanli::diagnose_draws(
      ds, c.names, stats.empty() ? nullptr : stats.data(), all.max_depth);
  std::printf("Processing csv files:");
  for (const auto& f : inv.csv_files) std::printf(" %s", f.c_str());
  std::printf("\n\n");
  if (stats.empty())
    std::printf(
        "These files have no NUTS sampler columns; checking R-hat and ESS "
        "only.\n\n");
  std::printf("%s", stanli::format_diagnostics(fd).c_str());
  return 0;
}

}  // namespace stanli::cli
