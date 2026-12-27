// The methods other than NUTS, each one call into the C API: fixed_param,
// optimize, variational, pathfinder, laplace and generate_quantities. The C
// API checks every option range and picks the log density program for the
// jacobian setting, so this file only maps arguments and writes rows.
#include "../csv_writer.hpp"
#include "cmdstan_csv.hpp"
#include "run.hpp"

#include <stanli/diagnose.hpp>

#include <utility>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace stanli::cli {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define CLI_M_NOINLINE __attribute__((noinline))
#define CLI_M_COLD __attribute__((noinline, cold))
#else
#define CLI_M_NOINLINE
#define CLI_M_COLD
#endif

constexpr size_t kErrLen = 4096;

CLI_M_NOINLINE std::string join_key(const char* prefix, const char* suffix) {
  std::string k(prefix);
  k += suffix;
  return k;
}

CLI_M_NOINLINE int64_t key_int(const Arguments& a, const char* prefix,
                               const char* suffix, int64_t min_v) {
  return int_arg(a, join_key(prefix, suffix), min_v);
}

CLI_M_NOINLINE double key_real(const Arguments& a, const char* prefix,
                               const char* suffix) {
  return a.real(join_key(prefix, suffix));
}

CLI_M_NOINLINE bool key_flag(const Arguments& a, const char* prefix,
                             const char* suffix) {
  return a.flag(join_key(prefix, suffix));
}

CLI_M_NOINLINE const std::string& key_text(const Arguments& a,
                                           const char* prefix,
                                           const char* suffix) {
  return a.text(join_key(prefix, suffix));
}

// A model built through the C API.
class Model {
 public:
  CLI_M_COLD Model(const Invocation& inv, uint32_t seed) {
    const std::string mir = compile_model_source(inv);
    const std::string data = read_data_json(inv.args);
    stanli_model_opts opts;
    stanli_model_opts_init(&opts);
    opts.seed = seed;
    opts.threads_per_chain = int_arg(inv.args, "threads_per_chain", 0);
    char err[kErrLen] = {0};
    m_ = stanli_model_new_with_opts(mir.c_str(), data.c_str(), &opts, err,
                                    sizeof err);
    if (!m_) throw std::runtime_error(err);
  }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  ~Model() { stanli_model_free(m_); }
  stanli_model* get() const { return m_; }
  int64_t n_params() const { return stanli_n_unconstrained(m_); }

  std::vector<std::string> output_names() const {
    std::vector<std::string> out;
    for (int64_t i = 0; i < stanli_n_output_columns(m_); ++i)
      out.push_back(stanli_output_column_name(m_, i));
    return out;
  }

  // Constrained values in a CmdStan JSON document, unconstrained.
  std::vector<double> unconstrain(const std::string& json) const {
    std::vector<double> q((size_t)n_params());
    char err[kErrLen] = {0};
    if (stanli_unconstrain_inits(m_, json.c_str(), nullptr, 0, q.data(),
                                 (size_t)n_params(), err, sizeof err))
      throw std::runtime_error(err);
    return q;
  }

  // The constrained parameters of one CSV row, as CmdStan JSON. Columns
  // are found by name, so any CmdStan CSV of this model will do.
  std::string parameters_json(const CsvDraws& csv, int64_t row) const {
    const int set = STANLI_CONSTRAINED_COLUMNS;
    std::string json = "{";
    int64_t column = 0;
    for (int64_t v = 0; v < stanli_n_variables(m_, set); ++v) {
      std::vector<int64_t> dims;
      int64_t size = 1;
      for (int64_t k = 0; k < stanli_variable_n_dims(m_, set, v); ++k) {
        dims.push_back(stanli_variable_dim(m_, set, v, k));
        size *= dims.back();
      }
      std::vector<double> values;
      for (int64_t i = 0; i < size; ++i, ++column) {
        if (column >= stanli_n_constrained(m_))
          throw std::runtime_error(
              "this model's parameter types cannot be read back from CSV");
        const std::string name = stanli_constrained_name(m_, column);
        const int64_t at = csv.column(name);
        if (at < 0)
          throw std::runtime_error(csv.path + " has no column " + name);
        values.push_back(csv.row(row)[at]);
      }
      if (v) json += ",";
      json += "\"" + std::string(stanli_variable_name(m_, set, v)) + "\":";
      json += nested_array(values, dims);
    }
    if (column != stanli_n_constrained(m_))
      throw std::runtime_error(
          "this model's parameter types cannot be read back from CSV");
    return json + "}";
  }

 private:
  // CmdStan's columns run first index fastest; JSON nests first index
  // outermost.
  static std::string nested_array(const std::vector<double>& values,
                                  const std::vector<int64_t>& dims) {
    std::string out;
    const auto emit = [&](const auto& self, size_t level, int64_t base,
                          int64_t stride) -> void {
      if (level == dims.size()) {
        const double v = values[(size_t)base];
        if (!std::isfinite(v))
          throw std::runtime_error(
              "a parameter value in the CSV is not finite");
        out += format_number(v, 17);
        return;
      }
      out += "[";
      for (int64_t i = 0; i < dims[level]; ++i) {
        if (i) out += ",";
        self(self, level + 1, base + i * stride, stride * dims[level]);
      }
      out += "]";
    };
    emit(emit, 0, 0, 1);
    return out;
  }

  stanli_model* m_ = nullptr;
};

// Where a method's rows go: one CmdStan CSV per chain, or stdout. `paths`
// comes from planned_outputs, which runs before the inputs are read; this
// opens (and truncates) the files, so build it only after reading them.
class MethodOutput {
 public:
  CLI_M_COLD MethodOutput(const Invocation& inv, int n_chains,
                          const std::vector<std::string>& paths)
      : digits_(output_digits(inv.args)) {
    if (inv.to_file()) {
      for (int c = 0; c < n_chains; ++c) {
        const int64_t id = chain_id_of(inv.args) + c;
        files_.push_back(std::make_unique<OutputFile>(paths[(size_t)c]));
        files_.back()->write(csv_preamble(inv, id));
        write_config_json(inv, paths[(size_t)c], id);
        writers_.push_back(std::make_unique<tooling::CsvWriter>(
            files_.back()->get(), digits_));
      }
    } else {
      writers_.push_back(std::make_unique<tooling::CsvWriter>(stdout, digits_));
    }
  }

  CLI_M_COLD void header(const std::vector<std::string>& prefix,
                         const std::vector<std::string>& names) {
    std::string line;
    for (const auto* list : {&prefix, &names})
      for (const auto& name : *list) line += (line.empty() ? "" : ",") + name;
    line += "\n";
    if (files_.empty()) {
      std::fputs(line.c_str(), stdout);
    } else {
      for (auto& f : files_) f->write(line);
    }
  }

  // Writes one row: `prefix` values, then `n` values from `row`.
  CLI_M_NOINLINE void row(int chain, const std::vector<double>& prefix,
                          const double* row, int64_t n) {
    auto& w = *writers_[files_.empty() ? 0 : (size_t)chain];
    for (double v : prefix) w.value(v);
    for (int64_t i = 0; i < n; ++i) w.value(row[i]);
    w.end_row();
  }

  // A `#` line in a chain's file; nothing on stdout, where only CSV goes.
  CLI_M_COLD void comment(int chain, const std::string& text) {
    if (files_.empty()) return;
    writers_[(size_t)chain]->flush();
    files_[(size_t)chain]->write(text);
  }

  void finish() {
    for (auto& w : writers_) w->flush();
    for (auto& f : files_) f->close();
    std::fflush(stdout);
  }

  int digits() const { return digits_; }

 private:
  int digits_;
  std::vector<std::unique_ptr<OutputFile>> files_;
  std::vector<std::unique_ptr<tooling::CsvWriter>> writers_;
};

// Service messages: on stdout beside CSV files, as CmdStan prints them, and
// on stderr when stdout carries the CSV.
struct LogTarget {
  std::FILE* stream;
  static void log(int32_t level, const char* text, void* user) {
    std::FILE* out = level > 0 ? stderr : static_cast<LogTarget*>(user)->stream;
    std::fprintf(out, "%s\n", text);
    std::fflush(out);
  }
};

// ADVI's messages, passed on as LogTarget does, with the step size that
// eta adaptation settled on kept from Stan's "Found best value [eta = X]".
struct VariationalLog {
  LogTarget target;
  std::string eta;
  static void log(int32_t level, const char* text, void* user) {
    auto* self = static_cast<VariationalLog*>(user);
    const std::string message = text;
    const std::string mark = "Found best value [eta = ";
    const size_t at = message.find(mark);
    if (at != std::string::npos) {
      const size_t begin = at + mark.size();
      const size_t end = message.find(']', begin);
      if (end != std::string::npos)
        self->eta = message.substr(begin, end - begin);
    }
    LogTarget::log(level, text, &self->target);
  }
};

void check(int rc, const char* err) {
  if (rc != 0) throw std::runtime_error(err);
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

// The starting point from init=: null for a radius, else the file's values
// unconstrained.
std::vector<double> init_point(const Model& model, const Arguments& a,
                               double& radius) {
  std::string file;
  if (init_radius_of(a, radius, file)) return {};
  return model.unconstrain(read_text_file(file));
}

// --summary and --diagnose for methods that return draws without NUTS's
// sampler columns.
void report_draws(const Invocation& inv, const std::vector<double>& values,
                  int64_t n_chains, int64_t n_draws,
                  const std::vector<std::string>& names) {
  if (!(inv.print_summary || inv.print_diagnostics) || n_draws <= 0) return;
  const stanli::DrawSet ds{values.data(), n_chains, n_draws,
                           (int64_t)names.size()};
  const auto sm = stanli::summarize(ds, names);
  if (inv.print_summary)
    std::fprintf(stderr, "\n%s\n", stanli::format_summary(sm).c_str());
  const auto fd = stanli::diagnose(ds, sm, nullptr, 10);
  std::fprintf(stderr, "%s", stanli::format_diagnostics(fd).c_str());
}

CLI_M_COLD int run_fixed_param(const Invocation& inv) {
  const Arguments& a = inv.args;
  static constexpr const char* kS = "method/sample";
  stanli_fixed_param_opts o;
  stanli_fixed_param_opts_init(&o);
  o.seed = seed_of(a);
  o.chains = key_int(a, kS, "/num_chains", 1);
  o.chain_id = first_chain_id(a, o.chains);
  o.samples = key_int(a, kS, "/num_samples", 0);
  o.thin = key_int(a, kS, "/thin", 1);
  o.refresh = inv.to_file() ? int_arg(a, "output/refresh", 0) : 0;
  std::string init_file;
  init_radius_of(a, o.init_radius, init_file);
  char err[kErrLen] = {0};
  if (stanli_fixed_param_opts_check(&o, err, sizeof err)) throw UsageError(err);
  const auto paths = planned_outputs(inv, o.chains);
  Model model(inv, o.seed);
  std::vector<double> inits;
  if (!init_file.empty()) {
    const auto q = model.unconstrain(read_text_file(init_file));
    for (int c = 0; c < o.chains; ++c)
      inits.insert(inits.end(), q.begin(), q.end());
    o.inits = inits.data();
  }
  MethodOutput out(inv, o.chains, paths);
  const auto names = model.output_names();
  const int64_t n_draws = stanli_fixed_param_n_draws(&o);
  std::vector<double> values((size_t)(o.chains * n_draws) * names.size());
  std::vector<double> seconds((size_t)o.chains);
  LogTarget log{inv.to_file() ? stdout : stderr};
  stanli_run_callbacks cb;
  stanli_run_callbacks_init(&cb);
  cb.log = &LogTarget::log;
  cb.log_user = &log;
  check(stanli_fixed_param(model.get(), &o, values.data(), seconds.data(), &cb,
                           err, sizeof err),
        err);
  const bool stats = inv.to_file() || inv.sampler_stats;
  out.header(stats ? std::vector<std::string>{"lp__", "accept_stat__"}
                   : std::vector<std::string>{},
             names);
  const std::vector<double> prefix =
      stats ? std::vector<double>{0, 0} : std::vector<double>{};
  for (int c = 0; c < o.chains; ++c) {
    for (int64_t i = 0; i < n_draws; ++i)
      out.row(c, prefix,
              values.data() + (c * n_draws + i) * (int64_t)names.size(),
              (int64_t)names.size());
    out.comment(c, elapsed_comments(
                       {{"Warm-up", 0.0}, {"Sampling", seconds[(size_t)c]}}));
  }
  out.finish();
  report_draws(inv, values, o.chains, n_draws, names);
  return 0;
}

// L-BFGS's controls under `path`, which optimize and pathfinder share.
CLI_M_COLD void read_lbfgs_controls(const Arguments& a, const char* path,
                                    double* init_alpha, double* tol_obj,
                                    double* tol_rel_obj, double* tol_grad,
                                    double* tol_rel_grad, double* tol_param,
                                    int32_t* history_size) {
  *init_alpha = key_real(a, path, "/init_alpha");
  *tol_obj = key_real(a, path, "/tol_obj");
  *tol_rel_obj = key_real(a, path, "/tol_rel_obj");
  *tol_grad = key_real(a, path, "/tol_grad");
  *tol_rel_grad = key_real(a, path, "/tol_rel_grad");
  *tol_param = key_real(a, path, "/tol_param");
  *history_size = (int32_t)key_int(a, path, "/history_size", 1);
}

// The optimize options from the arguments, with `jacobian` as given.
CLI_M_COLD stanli_optimize_opts optimize_opts(const Arguments& a,
                                              bool jacobian) {
  static constexpr const char* kP = "method/optimize";
  stanli_optimize_opts o;
  stanli_optimize_opts_init(&o);
  o.seed = seed_of(a);
  o.chain_id = chain_id_of(a);
  o.jacobian = jacobian;
  if (a.method() == "optimize") {
    o.iter = key_int(a, kP, "/iter", 1);
    read_lbfgs_controls(a, "method/optimize/algorithm/lbfgs", &o.init_alpha,
                        &o.tol_obj, &o.tol_rel_obj, &o.tol_grad,
                        &o.tol_rel_grad, &o.tol_param, &o.history_size);
  }
  std::string unused;
  init_radius_of(a, o.init_radius, unused);
  char err[kErrLen] = {0};
  if (stanli_optimize_opts_check(&o, err, sizeof err)) throw UsageError(err);
  return o;
}

CLI_M_COLD int run_optimize(const Invocation& inv) {
  const Arguments& a = inv.args;
  static constexpr const char* kP = "method/optimize";
  require(!key_flag(a, kP, "/save_iterations"),
          "save_iterations=1 is not supported: stanli's optimize reports "
          "only the optimum");
  stanli_optimize_opts o = optimize_opts(a, key_flag(a, kP, "/jacobian"));
  const auto paths = planned_outputs(inv, 1);
  Model model(inv, o.seed);
  const auto init = init_point(model, a, o.init_radius);
  o.init = init.empty() ? nullptr : init.data();
  MethodOutput out(inv, 1, paths);
  const auto names = model.output_names();
  std::vector<double> q((size_t)model.n_params()), values(names.size());
  double lp = 0;
  char err[kErrLen] = {0};
  const auto start = std::chrono::steady_clock::now();
  const int rc = stanli_optimize(model.get(), &o, q.data(), values.data(), &lp,
                                 nullptr, err, sizeof err);
  const double elapsed = seconds_since(start);
  out.header({"lp__"}, names);
  out.row(0, {lp}, values.data(), (int64_t)values.size());
  out.comment(0, rc == 0 ? "# Optimization terminated normally\n"
                         : "# Optimization terminated with error: " +
                               std::string(err) + "\n");
  out.comment(0, elapsed_comments({{"Optimization", elapsed}}));
  out.finish();
  if (rc != 0) {
    std::fprintf(stderr, "%s: optimization did not converge: %s\n",
                 inv.program.c_str(), err);
    return 1;
  }
  return 0;
}

CLI_M_COLD int run_variational(const Invocation& inv) {
  const Arguments& a = inv.args;
  static constexpr const char* kP = "method/variational";
  stanli_variational_opts o;
  stanli_variational_opts_init(&o);
  o.seed = seed_of(a);
  o.chain_id = chain_id_of(a);
  o.algorithm = key_text(a, kP, "/algorithm") == "fullrank"
                    ? STANLI_ADVI_FULLRANK
                    : STANLI_ADVI_MEANFIELD;
  o.iter = key_int(a, kP, "/iter", 1);
  o.grad_samples = key_int(a, kP, "/grad_samples", 1);
  o.elbo_samples = key_int(a, kP, "/elbo_samples", 1);
  o.eta = key_real(a, kP, "/eta");
  o.adapt_engaged = key_flag(a, kP, "/adapt/engaged");
  o.adapt_iter = key_int(a, kP, "/adapt/iter", 1);
  o.tol_rel_obj = key_real(a, kP, "/tol_rel_obj");
  o.eval_elbo = key_int(a, kP, "/eval_elbo", 1);
  o.output_samples = key_int(a, kP, "/output_samples", 1);
  std::string unused;
  init_radius_of(a, o.init_radius, unused);
  char err[kErrLen] = {0};
  if (stanli_variational_opts_check(&o, err, sizeof err)) throw UsageError(err);
  const auto paths = planned_outputs(inv, 1);
  Model model(inv, o.seed);
  const auto init = init_point(model, a, o.init_radius);
  o.init = init.empty() ? nullptr : init.data();
  MethodOutput out(inv, 1, paths);
  const auto names = model.output_names();
  const int64_t n = o.output_samples;
  const int64_t w = (int64_t)names.size();
  std::vector<double> mean((size_t)w), values((size_t)(n * w)), lp((size_t)n),
      lp_approx((size_t)n);
  VariationalLog log{{inv.to_file() ? stdout : stderr}, ""};
  stanli_run_callbacks cb;
  stanli_run_callbacks_init(&cb);
  cb.log = &VariationalLog::log;
  cb.log_user = &log;
  const auto start = std::chrono::steady_clock::now();
  check(stanli_variational(model.get(), &o, mean.data(), values.data(),
                           lp.data(), lp_approx.data(), &cb, err, sizeof err),
        err);
  const double elapsed = seconds_since(start);
  // CmdStan's layout: the adapted step size when adaptation ran (CmdStanPy
  // reads it), the mean of the approximation with zeros in the three
  // leading columns, then the draws with lp__ zero.
  out.header({"lp__", "log_p__", "log_g__"}, names);
  if (o.adapt_engaged && !log.eta.empty())
    out.comment(0,
                "# Stepsize adaptation complete.\n# eta = " + log.eta + "\n");
  out.row(0, {0, 0, 0}, mean.data(), w);
  for (int64_t i = 0; i < n; ++i)
    out.row(0, {0, lp[(size_t)i], lp_approx[(size_t)i]}, values.data() + i * w,
            w);
  out.comment(0, elapsed_comments({{"Variational", elapsed}}));
  out.finish();
  report_draws(inv, values, 1, n, names);
  return 0;
}

CLI_M_COLD int run_pathfinder(const Invocation& inv) {
  const Arguments& a = inv.args;
  static constexpr const char* kP = "method/pathfinder";
  const int64_t paths = a.integer(join_key(kP, "/num_paths"));
  require(paths == 1,
          "num_paths=" + std::to_string(paths) +
              " is not supported: stanli runs single-path Pathfinder only "
              "(Stan 2.40's multi-path service is unsafe); use num_paths=1");
  require(!key_flag(a, kP, "/save_single_paths"),
          "save_single_paths=1 is not supported; with one path the output "
          "file holds that path's draws");
  stanli_pathfinder_opts o;
  stanli_pathfinder_opts_init(&o);
  o.seed = seed_of(a);
  o.chain_id = chain_id_of(a);
  o.num_paths = 1;
  o.num_draws = key_int(a, kP, "/num_draws", 1);
  o.num_psis_draws = key_int(a, kP, "/num_psis_draws", 1);
  o.num_elbo_draws = key_int(a, kP, "/num_elbo_draws", 1);
  o.max_lbfgs_iters = key_int(a, kP, "/max_lbfgs_iters", 1);
  read_lbfgs_controls(a, kP, &o.init_alpha, &o.tol_obj, &o.tol_rel_obj,
                      &o.tol_grad, &o.tol_rel_grad, &o.tol_param,
                      &o.history_size);
  o.psis_resample = key_flag(a, kP, "/psis_resample");
  o.calculate_lp = key_flag(a, kP, "/calculate_lp");
  o.refresh = inv.to_file() ? int_arg(a, "output/refresh", 0) : 0;
  std::string unused;
  init_radius_of(a, o.init_radius, unused);
  char err[kErrLen] = {0};
  if (stanli_pathfinder_opts_check(&o, err, sizeof err)) throw UsageError(err);
  const auto out_paths = planned_outputs(inv, 1);
  Model model(inv, o.seed);
  const auto init = init_point(model, a, o.init_radius);
  o.inits = init.empty() ? nullptr : init.data();
  MethodOutput out(inv, 1, out_paths);
  const auto names = model.output_names();
  const int64_t max = stanli_pathfinder_max_draws(&o);
  const int64_t w = (int64_t)names.size();
  std::vector<double> values((size_t)(max * w)), lp((size_t)max),
      lp_approx((size_t)max), path((size_t)max);
  int64_t n = 0;
  LogTarget log{inv.to_file() ? stdout : stderr};
  stanli_run_callbacks cb;
  stanli_run_callbacks_init(&cb);
  cb.log = &LogTarget::log;
  cb.log_user = &log;
  const auto start = std::chrono::steady_clock::now();
  check(stanli_pathfinder(model.get(), &o, values.data(), lp.data(),
                          lp_approx.data(), path.data(), &n, nullptr, &cb, err,
                          sizeof err),
        err);
  const double elapsed = seconds_since(start);
  out.header({"lp_approx__", "lp__", "path__"}, names);
  for (int64_t i = 0; i < n; ++i)
    out.row(0, {lp_approx[(size_t)i], lp[(size_t)i], path[(size_t)i]},
            values.data() + i * w, w);
  out.comment(0, elapsed_comments({{"Pathfinder", elapsed}}));
  out.finish();
  values.resize((size_t)(n * w));
  report_draws(inv, values, 1, n, names);
  return 0;
}

// laplace's mode=: an optimize CSV, a JSON file of constrained values, or,
// when it is left out, a fresh optimize with the same jacobian setting.
std::vector<double> laplace_mode(const Invocation& inv, const Model& model,
                                 bool jacobian) {
  const std::string& file = inv.args.text("method/laplace/mode");
  if (file.empty()) {
    std::fprintf(stderr,
                 "%s: laplace: no mode given; optimizing first "
                 "(jacobian=%d)\n",
                 inv.program.c_str(), (int)jacobian);
    stanli_optimize_opts o = optimize_opts(inv.args, jacobian);
    double radius = 0;
    const auto init = init_point(model, inv.args, radius);
    o.init = init.empty() ? nullptr : init.data();
    std::vector<double> q((size_t)model.n_params());
    double lp = 0;
    char err[kErrLen] = {0};
    check(stanli_optimize(model.get(), &o, q.data(), nullptr, &lp, nullptr, err,
                          sizeof err),
          err);
    return q;
  }
  const bool json = file.size() >= 5 && file.substr(file.size() - 5) == ".json";
  if (json) return model.unconstrain(read_text_file(file));
  const CsvDraws csv = read_cmdstan_csv(file);
  if (csv.n_rows() < 1) throw std::runtime_error(file + " has no rows");
  const std::string method = csv.config_value("method", "optimize");
  if (method != "optimize")
    throw std::runtime_error(file + " is from method " + method +
                             ", not optimize");
  const std::string jac = csv.config_value("jacobian", jacobian ? "1" : "0");
  if ((jac == "true" || jac == "1") != jacobian)
    std::fprintf(stderr,
                 "%s: warning: the mode in %s was found with jacobian=%s, but "
                 "laplace uses jacobian=%d\n",
                 inv.program.c_str(), file.c_str(), jac.c_str(), (int)jacobian);
  return model.unconstrain(model.parameters_json(csv, csv.n_rows() - 1));
}

CLI_M_COLD int run_laplace(const Invocation& inv) {
  const Arguments& a = inv.args;
  static constexpr const char* kP = "method/laplace";
  stanli_laplace_opts o;
  stanli_laplace_opts_init(&o);
  o.seed = seed_of(a);
  o.draws = key_int(a, kP, "/draws", 1);
  o.jacobian = key_flag(a, kP, "/jacobian");
  o.calculate_lp = key_flag(a, kP, "/calculate_lp");
  o.refresh = inv.to_file() ? int_arg(a, "output/refresh", 0) : 0;
  char err[kErrLen] = {0};
  if (stanli_laplace_opts_check(&o, err, sizeof err)) throw UsageError(err);
  const auto paths = planned_outputs(inv, 1);
  Model model(inv, o.seed);
  const std::vector<double> mode = laplace_mode(inv, model, o.jacobian != 0);
  MethodOutput out(inv, 1, paths);
  const auto names = model.output_names();
  const int64_t n = o.draws;
  const int64_t w = (int64_t)names.size();
  std::vector<double> values((size_t)(n * w)), lp((size_t)n),
      lp_approx((size_t)n);
  LogTarget log{inv.to_file() ? stdout : stderr};
  stanli_run_callbacks cb;
  stanli_run_callbacks_init(&cb);
  cb.log = &LogTarget::log;
  cb.log_user = &log;
  const auto start = std::chrono::steady_clock::now();
  check(
      stanli_laplace_sample(model.get(), &o, mode.data(), values.data(),
                            lp.data(), lp_approx.data(), &cb, err, sizeof err),
      err);
  const double elapsed = seconds_since(start);
  out.header({"log_p__", "log_q__"}, names);
  for (int64_t i = 0; i < n; ++i)
    out.row(0, {lp[(size_t)i], lp_approx[(size_t)i]}, values.data() + i * w, w);
  out.comment(0, elapsed_comments({{"Laplace", elapsed}}));
  out.finish();
  report_draws(inv, values, 1, n, names);
  return 0;
}

CLI_M_COLD int run_generate_quantities(const Invocation& inv) {
  const Arguments& a = inv.args;
  static constexpr const char* kP = "method/generate_quantities";
  const std::string& fitted = key_text(a, kP, "/fitted_params");
  require(!fitted.empty(),
          "generate_quantities needs fitted_params=FILE.csv, the draws to "
          "generate from");
  const int n_chains = key_int(a, kP, "/num_chains", 1);
  const uint32_t seed = seed_of(a);
  const int id = first_chain_id(a, n_chains);
  const auto paths = planned_outputs(inv, n_chains);
  // Read every input before writing any output.
  std::vector<CsvDraws> inputs;
  for (int c = 0; c < n_chains; ++c)
    inputs.push_back(read_cmdstan_csv(chain_file(fitted, id + c, n_chains)));
  Model model(inv, seed);
  MethodOutput out(inv, n_chains, paths);
  stanli_model* m = model.get();
  const int64_t width = stanli_wa_n_columns(m);
  const int64_t first = stanli_wa_n_generated_start(m);
  if (width <= first)
    throw std::runtime_error("the model generates no quantities");
  std::vector<std::string> names;
  for (int64_t i = first; i < width; ++i)
    names.push_back(stanli_wa_column_name(m, i));
  out.header({}, names);
  std::vector<double> row((size_t)width), all;
  for (int c = 0; c < n_chains; ++c) {
    const CsvDraws& csv = inputs[(size_t)c];
    const auto start = std::chrono::steady_clock::now();
    stanli_wa_seed(m, seed, (uint32_t)(id + c));
    int64_t rejected = 0;
    for (int64_t i = csv.n_warmup; i < csv.n_rows(); ++i) {
      const auto q = model.unconstrain(model.parameters_json(csv, i));
      if (stanli_wa_row(m, q.data(), row.data()) != 0) {
        // A rejection in generated quantities: CmdStan writes the row's
        // columns as NaN and goes on.
        std::fill(row.begin(), row.end(),
                  std::numeric_limits<double>::quiet_NaN());
        ++rejected;
      }
      out.row(c, {}, row.data() + first, width - first);
      all.insert(all.end(), row.begin() + first, row.end());
    }
    if (rejected)
      std::fprintf(stderr,
                   "%s: chain %d: %lld of %lld draws could not produce "
                   "generated quantities, written as nan\n",
                   inv.program.c_str(), id + c, (long long)rejected,
                   (long long)csv.n_draws());
    out.comment(
        c, elapsed_comments({{"Generated Quantities", seconds_since(start)}}));
  }
  out.finish();
  // Chains may differ in length; the summary needs them equal.
  bool equal = true;
  for (const auto& csv : inputs)
    equal = equal && csv.n_draws() == inputs[0].n_draws();
  if (equal) report_draws(inv, all, n_chains, inputs[0].n_draws(), names);
  return 0;
}

#undef CLI_M_NOINLINE
#undef CLI_M_COLD

}  // namespace

int run_other_method(const Invocation& inv) {
  const std::string& method = inv.args.method();
  if (method == "sample") return run_fixed_param(inv);
  if (method == "optimize") return run_optimize(inv);
  if (method == "variational") return run_variational(inv);
  if (method == "pathfinder") return run_pathfinder(inv);
  if (method == "laplace") return run_laplace(inv);
  if (method == "generate_quantities") return run_generate_quantities(inv);
  throw UsageError("unknown method '" + method + "'");
}

}  // namespace stanli::cli
