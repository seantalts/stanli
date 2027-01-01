// Isolate sampler configuration from compiler numerics: run the same executor
// through our driver and the actual Stan service used by CmdStan, including
// the live RNG consumed by generated quantities between saved transitions.
#include "density_ops.hpp"
#include "models.hpp"
#include "env_helpers.hpp"

#include <stanli/compile.hpp>
#include <stanli/nuts.hpp>
#include <stanli/rejection.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/callbacks/structured_writer.hpp>
#include <stan/io/array_var_context.hpp>
#include <stan/io/empty_var_context.hpp>
#include <stan/math.hpp>
#include <stan/model/gradient.hpp>
#include <stan/model/log_prob_propto.hpp>
#include <stan/services/sample/hmc_nuts_dense_e.hpp>
#include <stan/services/sample/hmc_nuts_dense_e_adapt.hpp>
#include <stan/services/sample/hmc_nuts_diag_e.hpp>
#include <stan/services/sample/hmc_nuts_diag_e_adapt.hpp>
#include <stan/services/sample/hmc_nuts_unit_e_adapt.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <utility>
#include <vector>

namespace stanli {

// Test-only Stan model adapter for comparing run_nuts against Stan's services.
class ExecutorModel {
 public:
  explicit ExecutorModel(Executor& ex) : ex_(&ex) {}
  size_t num_params_r() const { return static_cast<size_t>(ex_->n_params()); }
  Executor& executor() const { return *ex_; }

  template <bool propto, bool jacobian, typename T>
  T log_prob(Eigen::Matrix<T, -1, 1>& q, std::ostream*) const {
    const int64_t n = ex_->n_params();
    if constexpr (std::is_same_v<T, double>) {
      for (int64_t i = 0; i < n; ++i) ex_->params_data()[i] = q(i);
      try {
        return ex_->forward();
      } catch (const std::exception& e) {
        if (ends_run(e)) throw;
        return -std::numeric_limits<double>::infinity();
      }
    } else {
      Eigen::Map<Eigen::VectorXd>(ex_->params_data(), n) =
          stan::math::value_of(q);
      double* grad =
          stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(
              n);
      double value;
      try {
        value = ex_->gradient(grad);
      } catch (const std::exception& e) {
        if (ends_run(e)) throw;
        return T(-std::numeric_limits<double>::infinity());
      }
      stan::math::vari** varis =
          stan::math::ChainableStack::instance_->memalloc_
              .alloc_array<stan::math::vari*>(n);
      for (int64_t i = 0; i < n; ++i) varis[i] = q(i).vi_;
      return stan::math::var(new stan::math::precomputed_gradients_vari(
          value, (size_t)n, varis, grad));
    }
  }
  template <bool propto, bool jacobian, typename T>
  T log_prob(std::vector<T>& params_r, std::vector<int>&,
             std::ostream* msgs) const {
    Eigen::Matrix<T, -1, 1> q = Eigen::Map<Eigen::Matrix<T, -1, 1>>(
        params_r.data(), (Eigen::Index)params_r.size());
    return log_prob<propto, jacobian, T>(q, msgs);
  }
  void unconstrained_param_names(std::vector<std::string>& names, bool = true,
                                 bool = true) const {
    for (int64_t i = 0; i < ex_->n_params(); ++i)
      names.push_back("q." + std::to_string(i + 1));
  }
  void constrained_param_names(std::vector<std::string>& names, bool = true,
                               bool = true) const {
    unconstrained_param_names(names);
  }
  void get_param_names(std::vector<std::string>& names, bool = true,
                       bool = true) const {
    unconstrained_param_names(names);
  }
  void get_dims(std::vector<std::vector<size_t>>& dims, bool = true,
                bool = true) const {
    dims.assign((size_t)ex_->n_params(), std::vector<size_t>{});
  }
  template <typename RNG>
  void write_array(RNG&, std::vector<double>& params_r, std::vector<int>&,
                   std::vector<double>& values, bool = true, bool = true,
                   std::ostream* = nullptr) const {
    values.assign(params_r.begin(), params_r.end());
  }
  template <typename RNG>
  void write_array(RNG&, Eigen::Matrix<double, -1, 1>& params_r,
                   Eigen::Matrix<double, -1, 1>& values, bool = true,
                   bool = true, std::ostream* = nullptr) const {
    values = params_r;
  }
  template <typename Context>
  void transform_inits(const Context&, std::vector<int>&, std::vector<double>&,
                       std::ostream* = nullptr) const {
    throw std::runtime_error("test adapter does not take constrained inits");
  }
  void unconstrain_array(const std::vector<double>& params_constrained_r,
                         std::vector<double>& params_r,
                         std::ostream* = nullptr) const {
    params_r.assign(params_constrained_r.begin(), params_constrained_r.end());
  }

 private:
  Executor* ex_;
};

}  // namespace stanli

namespace stan::model {
template <>
inline void gradient<stanli::ExecutorModel>(const stanli::ExecutorModel& model,
                                            const Eigen::VectorXd& x, double& f,
                                            Eigen::VectorXd& grad_f,
                                            callbacks::logger& logger) {
  stanli::Executor& ex = model.executor();
  const int64_t n = ex.n_params();
  Eigen::Map<Eigen::VectorXd>(ex.params_data(), n) = x;
  if (grad_f.size() != n) grad_f.resize(n);
  try {
    f = ex.gradient(grad_f.data());
  } catch (const std::exception& e) {
    if (stanli::ends_run(e)) throw;
    logger.error(e.what());
    f = -std::numeric_limits<double>::infinity();
    grad_f.setZero();
  }
}
template <>
inline double log_prob_propto<true, stanli::ExecutorModel>(
    const stanli::ExecutorModel& model, Eigen::VectorXd& params_r,
    std::ostream* msgs) {
  return model.template log_prob<true, true, double>(params_r, msgs);
}
}  // namespace stan::model

namespace {

struct Rows : stan::callbacks::writer {
  std::vector<std::vector<double>> rows;
  void operator()(const std::vector<double>& row) override {
    rows.push_back(row);
  }
};

std::unique_ptr<stanli::Executor> make_executor(bool schools) {
  using namespace stanli;
  if (schools) {
    auto m = testmodels::eight_schools();
    OpListRunner runner(std::move(m.graph));
    testmodels::fill_eight_schools_data(m, runner);
    return std::make_unique<Executor>(runner.executor());
  }
  OpList g;
  const int x = g.add_slot(4, true);
  const int zero = g.add_slot(1, false);
  const int one = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  stanli::testutil::add_density(g, OP_NORMAL_LPDF, {x, zero, one}, lp);
  g.result_slot = lp;
  OpListRunner runner(std::move(g));
  runner.value_ptr(zero)[0] = 0.0;
  runner.value_ptr(one)[0] = 1.0;
  return std::make_unique<Executor>(runner.executor());
}

// The reference side of an explicit start: Stan's initialize reads it by
// the adapter's unconstrained names.
struct InitModel : stanli::ExecutorModel {
  using stanli::ExecutorModel::ExecutorModel;
  template <typename Context>
  void transform_inits(const Context& context, std::vector<int>&,
                       std::vector<double>& params_r,
                       std::ostream* = nullptr) const {
    std::vector<std::string> names;
    unconstrained_param_names(names);
    params_r.resize(names.size());
    for (size_t i = 0; i < names.size(); ++i)
      params_r[i] = context.vals_r(names[i]).at(0);
  }
};

// Scenario 4 starts from an explicit point. CmdStan still builds its random
// context first, so the chain's stream has moved on by one uniform draw per
// parameter before the first transition.
bool compare(bool schools, int scenario) {
  stanli::NutsConfig cfg;
  cfg.seed = 17 + scenario;
  cfg.chain_id = 1 + scenario;
  cfg.samples = 30;
  cfg.warmup = scenario == 0 ? 0 : scenario == 1 ? 30 : 200;
  cfg.save_warmup = scenario == 1 || scenario == 2;
  cfg.thin = scenario == 2 ? 2 : scenario == 3 ? 3 : 1;
  cfg.init_radius = scenario == 3 ? 0.0 : 2.0;
  cfg.delta = scenario == 2 ? 0.9 : 0.8;
  cfg.max_depth = scenario == 1 ? 5 : 8;

  auto ours = make_executor(schools);
  auto reference = make_executor(schools);
  std::vector<double> start((size_t)ours->n_params());
  for (size_t i = 0; i < start.size(); ++i) start[i] = 0.3 - 0.1 * (double)i;
  if (scenario == 4) cfg.init = start.data();
  stanli::SamplerStats stats;
  const auto draws = stanli::run_nuts(*ours, cfg, &stats);

  InitModel model(*reference);
  std::vector<std::string> names;
  if (scenario == 4) model.unconstrained_param_names(names);
  const std::vector<std::vector<size_t>> dims(names.size());
  stan::io::array_var_context init(
      names, scenario == 4 ? start : std::vector<double>{}, dims);
  stan::callbacks::interrupt interrupt;
  stan::callbacks::logger logger;
  stan::callbacks::writer init_writer, diagnostic_writer;
  Rows writer;
  const int status = stan::services::sample::hmc_nuts_diag_e_adapt(
      model, init, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.warmup,
      cfg.samples, cfg.thin, cfg.save_warmup, 0, 1.0, 0.0, cfg.max_depth,
      cfg.delta, 0.05, 0.75, 10.0, 75, 50, 25, interrupt, logger, init_writer,
      writer, diagnostic_writer);
  const char* name = schools ? "eight-schools" : "normal";
  const size_t expected =
      (cfg.samples + cfg.thin - 1) / cfg.thin +
      (cfg.save_warmup ? (cfg.warmup + cfg.thin - 1) / cfg.thin : 0);
  if (status != 0 || draws.size() != expected ||
      stats.rows.size() != expected || writer.rows.size() != expected) {
    std::printf("FAIL %s case %d: status %d, rows %zu/%zu, expected %zu\n",
                name, scenario, status, draws.size(), writer.rows.size(),
                expected);
    return false;
  }
  for (size_t r = 0; r < expected; ++r) {
    std::vector<double> row(stats.rows[r].begin(), stats.rows[r].end());
    row.insert(row.end(), draws[r].begin(), draws[r].end());
    if (row.size() != writer.rows[r].size()) {
      std::printf("FAIL %s case %d row %zu: width %zu != %zu\n", name, scenario,
                  r, row.size(), writer.rows[r].size());
      return false;
    }
    for (size_t c = 0; c < row.size(); ++c) {
      const double want = writer.rows[r][c];
      if (!std::isfinite(row[c]) || !std::isfinite(want) ||
          std::memcmp(&row[c], &want, sizeof(double)) != 0) {
        std::printf("FAIL %s case %d row %zu column %zu: %.17g != %.17g\n",
                    name, scenario, r, c, row[c], want);
        return false;
      }
    }
  }
  std::printf("PASS %s case %d: %zu rows bitwise equal to Stan service\n", name,
              scenario, expected);
  return true;
}

struct MetricCapture : stan::callbacks::structured_writer {
  using stan::callbacks::structured_writer::write;
  bool has_step = false;
  double step = 0;
  std::vector<double> inv;
  void write(const std::string& key, double value) override {
    if (key == "stepsize") {
      step = value;
      has_step = true;
    }
  }
  void write(const std::string& key, const Eigen::MatrixXd& m) override {
    if (key == "inv_metric") inv.assign(m.data(), m.data() + m.size());
  }
  void write(const std::string& key, const Eigen::VectorXd& v) override {
    if (key == "inv_metric") inv.assign(v.data(), v.data() + v.size());
  }
};

struct MetricCase {
  const char* label;
  stanli::Metric metric;
  bool adapt;
  bool supply_inv;
  double step_size;
  int warmup;
  bool save_warmup;
  int thin;
};

std::vector<double> sample_inv_metric(stanli::Metric metric, int n) {
  if (metric == stanli::Metric::Diag) {
    std::vector<double> d(n);
    for (int i = 0; i < n; ++i) d[i] = 0.4 + 0.35 * i;
    return d;
  }
  std::vector<double> m((size_t)n * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      m[(size_t)i * n + j] =
          i == j ? 0.5 + 0.2 * i : 0.15 / (1.0 + std::abs(i - j));
  return m;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * 8));
}

bool compare_metric(bool schools, const MetricCase& k, int index) {
  stanli::NutsConfig cfg;
  cfg.seed = 31 + index;
  cfg.chain_id = 2 + index;
  cfg.samples = 30;
  cfg.warmup = k.warmup;
  cfg.save_warmup = k.save_warmup;
  cfg.thin = k.thin;
  cfg.max_depth = 8;
  cfg.metric = k.metric;
  cfg.adapt = k.adapt;
  cfg.step_size = k.step_size;

  auto ours = make_executor(schools);
  auto reference = make_executor(schools);
  const int n = (int)ours->n_params();
  std::vector<double> inv;
  if (k.supply_inv) {
    inv = sample_inv_metric(k.metric, n);
    cfg.inv_metric = inv.data();
  }
  stanli::SamplerStats stats;
  stanli::SamplingReport report;
  const auto draws = stanli::run_nuts(*ours, cfg, &stats, {}, {}, &report);

  stanli::ExecutorModel model(*reference);
  stan::io::empty_var_context init;
  stan::callbacks::interrupt interrupt;
  stan::callbacks::logger logger;
  stan::callbacks::writer init_writer, diagnostic_writer;
  Rows writer;
  MetricCapture captured;
  const std::vector<std::string> names =
      k.supply_inv ? std::vector<std::string>{"inv_metric"}
                   : std::vector<std::string>{};
  std::vector<std::vector<size_t>> dims;
  if (k.supply_inv)
    dims.push_back(k.metric == stanli::Metric::Dense
                       ? std::vector<size_t>{(size_t)n, (size_t)n}
                       : std::vector<size_t>{(size_t)n});
  stan::io::array_var_context inv_context(names, inv, dims);
  int status = -1;
  using stanli::Metric;
  if (k.adapt) {
    if (k.metric == Metric::Unit) {
      status = stan::services::sample::hmc_nuts_unit_e_adapt(
          model, init, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.warmup,
          cfg.samples, cfg.thin, cfg.save_warmup, 0, cfg.step_size, 0.0,
          cfg.max_depth, cfg.delta, 0.05, 0.75, 10.0, interrupt, logger,
          init_writer, writer, diagnostic_writer, captured);
    } else if (k.metric == Metric::Diag) {
      if (k.supply_inv)
        status = stan::services::sample::hmc_nuts_diag_e_adapt(
            model, init, inv_context, cfg.seed, cfg.chain_id, cfg.init_radius,
            cfg.warmup, cfg.samples, cfg.thin, cfg.save_warmup, 0,
            cfg.step_size, 0.0, cfg.max_depth, cfg.delta, 0.05, 0.75, 10.0, 75,
            50, 25, interrupt, logger, init_writer, writer, diagnostic_writer,
            captured);
      else
        status = stan::services::sample::hmc_nuts_diag_e_adapt(
            model, init, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.warmup,
            cfg.samples, cfg.thin, cfg.save_warmup, 0, cfg.step_size, 0.0,
            cfg.max_depth, cfg.delta, 0.05, 0.75, 10.0, 75, 50, 25, interrupt,
            logger, init_writer, writer, diagnostic_writer, captured);
    } else {
      if (k.supply_inv)
        status = stan::services::sample::hmc_nuts_dense_e_adapt(
            model, init, inv_context, cfg.seed, cfg.chain_id, cfg.init_radius,
            cfg.warmup, cfg.samples, cfg.thin, cfg.save_warmup, 0,
            cfg.step_size, 0.0, cfg.max_depth, cfg.delta, 0.05, 0.75, 10.0, 75,
            50, 25, interrupt, logger, init_writer, writer, diagnostic_writer,
            captured);
      else
        status = stan::services::sample::hmc_nuts_dense_e_adapt(
            model, init, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.warmup,
            cfg.samples, cfg.thin, cfg.save_warmup, 0, cfg.step_size, 0.0,
            cfg.max_depth, cfg.delta, 0.05, 0.75, 10.0, 75, 50, 25, interrupt,
            logger, init_writer, writer, diagnostic_writer, captured);
    }
  } else {
    if (k.metric == Metric::Diag)
      status = stan::services::sample::hmc_nuts_diag_e(
          model, init, inv_context, cfg.seed, cfg.chain_id, cfg.init_radius,
          cfg.warmup, cfg.samples, cfg.thin, cfg.save_warmup, 0, cfg.step_size,
          0.0, cfg.max_depth, interrupt, logger, init_writer, writer,
          diagnostic_writer);
    else
      status = stan::services::sample::hmc_nuts_dense_e(
          model, init, inv_context, cfg.seed, cfg.chain_id, cfg.init_radius,
          cfg.warmup, cfg.samples, cfg.thin, cfg.save_warmup, 0, cfg.step_size,
          0.0, cfg.max_depth, interrupt, logger, init_writer, writer,
          diagnostic_writer);
  }

  const char* name = schools ? "eight-schools" : "normal";
  const size_t expected =
      (cfg.samples + cfg.thin - 1) / cfg.thin +
      (cfg.save_warmup ? (cfg.warmup + cfg.thin - 1) / cfg.thin : 0);
  if (status != 0 || draws.size() != expected ||
      stats.rows.size() != expected || writer.rows.size() != expected) {
    std::printf(
        "FAIL %s metric case '%s': status %d, rows %zu/%zu, expected %zu\n",
        name, k.label, status, draws.size(), writer.rows.size(), expected);
    return false;
  }
  for (size_t r = 0; r < expected; ++r) {
    std::vector<double> row(stats.rows[r].begin(), stats.rows[r].end());
    row.insert(row.end(), draws[r].begin(), draws[r].end());
    if (row.size() != writer.rows[r].size() ||
        std::memcmp(row.data(), writer.rows[r].data(), row.size() * 8)) {
      std::printf(
          "FAIL %s metric case '%s' row %zu differs from Stan service\n", name,
          k.label, r);
      return false;
    }
    if (!k.adapt && stats.rows[r][2] != k.step_size) {
      std::printf(
          "FAIL %s metric case '%s' row %zu: stepsize__ %.17g != %.17g\n", name,
          k.label, r, stats.rows[r][2], k.step_size);
      return false;
    }
  }

  std::vector<double> want_inv;
  double want_step = k.step_size;
  if (k.adapt) {
    if (!captured.has_step) {
      std::printf("FAIL %s metric case '%s': no metric writer record\n", name,
                  k.label);
      return false;
    }
    want_step = captured.step;
    if (k.metric != Metric::Unit) want_inv = captured.inv;
  } else if (k.metric != Metric::Unit) {
    want_inv = inv;
  }
  if (std::memcmp(&report.step_size, &want_step, 8) ||
      !same_bits(report.inv_metric, want_inv)) {
    std::printf(
        "FAIL %s metric case '%s': report step %.17g (want %.17g), "
        "inv_metric size %zu (want %zu) or contents differ\n",
        name, k.label, report.step_size, want_step, report.inv_metric.size(),
        want_inv.size());
    return false;
  }
  if (k.adapt && k.warmup >= 100 && k.metric != Metric::Unit && !k.supply_inv &&
      same_bits(report.inv_metric, sample_inv_metric(k.metric, n))) {
    std::printf("FAIL %s metric case '%s': metric never adapted\n", name,
                k.label);
    return false;
  }
  std::printf(
      "PASS %s metric case '%s': %zu rows bitwise equal to Stan "
      "service, step size %.17g\n",
      name, k.label, expected, report.step_size);
  return true;
}

bool throws_invalid(const stanli::NutsConfig& cfg, const char* what) {
  auto ex = make_executor(false);
  try {
    stanli::run_nuts(*ex, cfg);
  } catch (const std::invalid_argument& e) {
    std::printf("PASS invalid %s rejected: %s\n", what, e.what());
    return true;
  } catch (const std::exception& e) {
    std::printf("FAIL invalid %s threw a different type: %s\n", what, e.what());
    return false;
  }
  std::printf("FAIL invalid %s was accepted\n", what);
  return false;
}

bool check_invalid_inputs() {
  using stanli::Metric;
  bool ok = true;
  const int n = 4;
  stanli::NutsConfig base;
  base.warmup = 5;
  base.samples = 5;

  std::vector<double> bad_dense((size_t)n * n, 0.0);
  for (int i = 0; i < n; ++i) bad_dense[(size_t)i * n + i] = 1.0;
  bad_dense[1 * n + 1] = -2.0;
  auto cfg = base;
  cfg.metric = Metric::Dense;
  cfg.inv_metric = bad_dense.data();
  ok &= throws_invalid(cfg, "non-SPD dense inv_metric");

  std::vector<double> bad_diag{1.0, 2.0, 0.0, 1.0};
  cfg = base;
  cfg.inv_metric = bad_diag.data();
  ok &= throws_invalid(cfg, "zero diag inv_metric entry");
  bad_diag[2] = std::numeric_limits<double>::quiet_NaN();
  ok &= throws_invalid(cfg, "NaN diag inv_metric entry");

  std::vector<double> some(n, 1.0);
  cfg = base;
  cfg.metric = Metric::Unit;
  cfg.inv_metric = some.data();
  ok &= throws_invalid(cfg, "unit_e with inv_metric");

  for (double bad : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    cfg = base;
    cfg.step_size = bad;
    ok &= throws_invalid(cfg, "step_size");
  }
  return ok;
}

// An independent write_array implementation for the Stan fixtures below.
// Keep this test adapter separate from the production optimizer callback,
// which has no reason to participate in a sampler's RNG schedule.
struct RngModel : stanli::ExecutorModel {
  bool vector;
  bool reject;
  std::vector<std::string> names;
  RngModel(stanli::Executor& ex, bool v, bool r, std::vector<std::string> n)
      : ExecutorModel(ex), vector(v), reject(r), names(std::move(n)) {}

  void constrained_param_names(std::vector<std::string>& out, bool = true,
                               bool gq = true) const {
    out.insert(out.end(), names.begin(), gq ? names.end() : names.begin() + 1);
  }

  template <typename RNG>
  void write_array(RNG& rng, std::vector<double>& q, std::vector<int>&,
                   std::vector<double>& out, bool = true, bool gq = true,
                   std::ostream* = nullptr) const {
    using namespace stan::math;
    out = q;
    if (!gq) return;
    if (vector) {
      out.push_back(normal_rng(q[0], 1.0, rng));
      const auto batch =
          normal_rng(Eigen::VectorXd::Constant(3, q[0]), 0.7, rng);
      out.insert(out.end(), batch.begin(), batch.end());
      if (reject && q[0] < 0)
        throw std::domain_error("reject after random draws");
      out.push_back(normal_rng(q[0], 1.0, rng));
    } else {
      out.push_back(poisson_log_rng(0.3, rng));
      out.push_back(uniform_rng(-2.0, 3.0, rng));
      out.push_back(bernoulli_rng(0.4, rng));
      out.push_back(normal_rng(q[0], 1.2, rng));
      out.push_back(lognormal_rng(0.2, 0.7, rng));
      out.push_back(2 + binomial_rng(5, inv_logit(q[0]), rng));
      out.push_back(gumbel_rng(0.5, 1.3, rng));
      out.push_back(exponential_rng(1.6, rng));
    }
  }
};

bool compare_rng(int mode, int scenario) {
  using namespace stanli;
  const bool vector = mode != 0;
  const bool reject = mode == 2;
  const char* fixture = reject   ? "gq_rng_stream_reject"
                        : vector ? "gq_rng_stream"
                                 : "gq_scalar_rng";
  std::ifstream f(std::string("tests/fixtures/") + fixture + ".mir");
  std::ostringstream source;
  source << f.rdbuf();
  auto cm = compile_model(source.str(), DataMap{});
  Executor ours(std::move(cm.program));
  Executor reference(ours);
  auto wa = std::make_unique<Executor>(std::move(cm.write_array->program));
  auto evaluate = [&](const double* q, WaRng& rng) {
    wa->params_data()[0] = q[0];
    wa->run_forward_only(EvalState{&rng});
    std::vector<double> row;
    for (const auto& col : cm.write_array->columns)
      for (int64_t i = 0; i < col.len; ++i)
        row.push_back(
            std::as_const(*wa).value_ptr(col.slot)[col.storage_index(i)]);
    return row;
  };
  WaRng probe(123);
  const double good = 1.0;
  evaluate(&good, probe);
  const auto names = CompiledModel::csv_names(cm.write_array->columns);
  if (names.size() != (vector ? 6u : 9u)) {
    std::printf("FAIL RNG columns %s width=%zu\n", fixture, names.size());
    return false;
  }
  NutsConfig cfg;
  cfg.seed = 17 + scenario;
  cfg.chain_id = 1 + scenario;
  cfg.warmup = scenario == 0 ? 0 : scenario == 1 ? 30 : 200;
  cfg.samples = 80;
  cfg.thin = scenario == 1 ? 2 : scenario >= 2 ? 3 : 1;
  cfg.save_warmup = scenario == 1 || scenario == 2;
  cfg.init_radius = scenario == 2 ? 0.0 : 2.0;
  cfg.max_depth = 5;
  cfg.retain_draws = scenario != 2;
  std::vector<std::vector<double>> values;
  std::vector<std::vector<double>> streamed_draws;
  std::vector<bool> rejected;
  cfg.on_stored = [&](int64_t index, const double* q, WaRng& rng,
                      const SamplerRow&) {
    if (index != (int64_t)streamed_draws.size())
      throw std::runtime_error("stored index skipped a row");
    streamed_draws.emplace_back(q, q + ours.n_params());
    try {
      values.push_back(evaluate(q, rng));
      rejected.push_back(false);
    } catch (const std::domain_error&) {
      values.emplace_back(names.size(),
                          std::numeric_limits<double>::quiet_NaN());
      rejected.push_back(true);
    }
  };
  SamplerStats stats;
  const auto retained = run_nuts(ours, cfg, &stats);
  if (cfg.retain_draws ? retained != streamed_draws : !retained.empty())
    return false;
  const auto& draws = streamed_draws;
  RngModel model(reference, vector, reject, names);
  stan::io::empty_var_context init;
  stan::callbacks::interrupt interrupt;
  stan::callbacks::logger logger;
  stan::callbacks::writer init_writer, diagnostic_writer;
  Rows writer;
  const int status = stan::services::sample::hmc_nuts_diag_e_adapt(
      model, init, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.warmup,
      cfg.samples, cfg.thin, cfg.save_warmup, 0, 1.0, 0.0, cfg.max_depth,
      cfg.delta, 0.05, 0.75, 10.0, 75, 50, 25, interrupt, logger, init_writer,
      writer, diagnostic_writer);
  if (status || draws.size() != writer.rows.size() || draws.empty())
    return false;
  size_t failures = 0, successes = 0;
  for (size_t r = 0; r < draws.size(); ++r) {
    std::vector<double> row(stats.rows[r].begin(), stats.rows[r].end());
    row.insert(row.end(), values[r].begin(), values[r].end());
    // Stan retains the prefix of a rejected write_array. Stanli writes the
    // whole output row as NaN; the sampler state and next draws must agree.
    row[7] = draws[r][0];
    const size_t width = rejected[r] ? 8 : row.size();
    failures += rejected[r];
    successes += !rejected[r];
    if (writer.rows[r].size() != row.size() ||
        std::isnan(writer.rows[r].back()) != rejected[r])
      return false;
    for (size_t c = 0; c < width; ++c)
      if (std::memcmp(&row[c], &writer.rows[r][c], sizeof(double))) {
        std::printf("FAIL RNG %s case=%d row=%zu col=%zu: %.17g != %.17g\n",
                    fixture, scenario, r, c, row[c], writer.rows[r][c]);
        return false;
      }
  }
  if (!successes || (reject && !failures)) return false;
  std::printf("PASS RNG %s case=%d: %zu rows bitwise, %zu rejections\n",
              fixture, scenario, draws.size(), failures);
  return true;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int failures = 0;
  for (bool schools : {false, true})
    for (int scenario = 0; scenario < 5; ++scenario)
      if (!compare(schools, scenario)) ++failures;
  using stanli::Metric;
  const MetricCase metric_cases[] = {
      {"dense_e adapt, default metric", Metric::Dense, true, false, 1.0, 200,
       false, 1},
      {"dense_e adapt, supplied metric", Metric::Dense, true, true, 0.3, 100,
       true, 1},
      {"diag_e adapt, supplied metric", Metric::Diag, true, true, 0.3, 100,
       true, 2},
      {"unit_e adapt", Metric::Unit, true, false, 1.0, 60, true, 1},
      {"dense_e fixed", Metric::Dense, false, true, 0.25, 0, false, 1},
      {"diag_e fixed with warmup", Metric::Diag, false, true, 0.25, 20, true,
       1},
  };
  int index = 0;
  for (bool schools : {false, true})
    for (const auto& k : metric_cases) {
#ifdef _WIN32
      // Kept skipped until validated on Windows: test_sampler_parity is built
      // without the MinGW-w64 GCC -O1 workaround used by
      // test_sampler_extreme_parity (see CMakeLists.txt for the upstream
      // deps/stan hmc_nuts_* template miscompilation note).
      if (k.metric == Metric::Diag && !k.adapt) {
        std::printf("SKIP %s on Windows: hmc_nuts_diag_e crashes there\n",
                    k.label);
        ++index;
        continue;
      }
#endif
      if (!compare_metric(schools, k, index++)) ++failures;
    }
  if (!check_invalid_inputs()) ++failures;
  for (int mode = 0; mode < 3; ++mode)
    for (int scenario = 0; scenario < 4; ++scenario)
      if (!compare_rng(mode, scenario)) ++failures;
  return failures != 0;
}
