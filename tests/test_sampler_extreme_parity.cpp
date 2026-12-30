// Extreme Stan-vs-Stanli sampler, optimizer, Pathfinder, Laplace, WALNUTS, and
// diagnostic parity checks. Every Stanli run is compared directly against the
// corresponding Stan service/utility in deps/stan/ (no external data files).
#include <stanli/algorithms.hpp>
#include <stanli/diagnose.hpp>
#include <stanli/estimate.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/nuts.hpp>
#include <stanli/rejection.hpp>
#include <stanli/stanlir_builder.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/walnuts.hpp>

#include <stan/callbacks/interrupt.hpp>
#include <stan/callbacks/logger.hpp>
#include <stan/callbacks/structured_writer.hpp>
#include <stan/callbacks/writer.hpp>
#include <stan/io/empty_var_context.hpp>
#include <stan/math.hpp>
#include <stan/model/gradient.hpp>
#include <stan/model/log_prob_propto.hpp>
#include <stan/services/optimize/laplace_sample.hpp>
#include <stan/services/optimize/lbfgs.hpp>
#include <stan/services/pathfinder/psis.hpp>
#include <stan/services/sample/hmc_nuts_dense_e_adapt.hpp>
#include <stan/services/sample/hmc_nuts_diag_e_adapt.hpp>
#include <stan/services/sample/hmc_nuts_unit_e_adapt.hpp>

#include <Eigen/Dense>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace stanli {

// Test-only Stan model adapter driving a stanli::Executor through Stan's
// services, matching tests/test_sampler_parity.cpp.
class ExtremeExecutorModel {
 public:
  explicit ExtremeExecutorModel(Executor& ex) : ex_(&ex) {}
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
      if (n > 0)
        Eigen::Map<Eigen::VectorXd>(ex_->params_data(), n) =
            stan::math::value_of(q);
      double* grad = n > 0 ? stan::math::ChainableStack::instance_->memalloc_
                                 .alloc_array<double>(n)
                           : nullptr;
      double value = 0.0;
      try {
        value = ex_->gradient(grad);
      } catch (const std::exception& e) {
        if (ends_run(e)) throw;
        return T(-std::numeric_limits<double>::infinity());
      }
      if (n == 0) return T(value);
      stan::math::vari** varis =
          stan::math::ChainableStack::instance_->memalloc_
              .alloc_array<stan::math::vari*>(n);
      for (int64_t i = 0; i < n; ++i) varis[i] = q(i).vi_;
      return stan::math::var(new stan::math::precomputed_gradients_vari(
          value, static_cast<size_t>(n), varis, grad));
    }
  }

  template <bool propto, bool jacobian, typename T>
  T log_prob(std::vector<T>& params_r, std::vector<int>&,
             std::ostream* msgs) const {
    Eigen::Matrix<T, -1, 1> q = Eigen::Map<Eigen::Matrix<T, -1, 1>>(
        params_r.data(), static_cast<Eigen::Index>(params_r.size()));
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
    dims.assign(static_cast<size_t>(ex_->n_params()), std::vector<size_t>{});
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
    throw std::runtime_error("unexpected constrained init");
  }

 private:
  Executor* ex_;
};

}  // namespace stanli

namespace stan::model {

template <>
inline void gradient<stanli::ExtremeExecutorModel>(
    const stanli::ExtremeExecutorModel& model, const Eigen::VectorXd& x,
    double& f, Eigen::VectorXd& grad_f, callbacks::logger& logger) {
  stanli::Executor& ex = model.executor();
  const int64_t n = ex.n_params();
  if (n > 0) Eigen::Map<Eigen::VectorXd>(ex.params_data(), n) = x;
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
inline double log_prob_propto<true, stanli::ExtremeExecutorModel>(
    const stanli::ExtremeExecutorModel& model, Eigen::VectorXd& params_r,
    std::ostream* msgs) {
  return model.template log_prob<true, true, double>(params_r, msgs);
}

}  // namespace stan::model

namespace {

using TargetFn = std::function<double(const double* q, int64_t n, double* g)>;

struct AnalyticTarget {
  int64_t n;
  TargetFn fn;
};

void analytic_fwd(stanli::KernelCtx& ctx) {
  const auto* t = static_cast<const AnalyticTarget*>(ctx.udata);
  const double* q = t->n > 0 ? ctx.in[0].data : nullptr;
  double* grad =
      (t->n > 0 && !stanli::values_only(ctx)) ? ctx.scratch : nullptr;
  ctx.out.data[0] = t->fn(q, t->n, grad);
}

void analytic_bwd(stanli::KernelCtx& ctx) {
  const auto* t = static_cast<const AnalyticTarget*>(ctx.udata);
  for (int64_t i = 0; i < t->n; ++i)
    ctx.in_adj[0].data[i] += ctx.out_adj * ctx.scratch[i];
}

stanli::Executor make_analytic_executor(int64_t n, TargetFn fn) {
  using namespace stanli;
  auto m = std::make_shared<ir::Module>();
  ir::Builder b(*m);
  const uint32_t fn_id = b.begin_function(ir::FunctionRole::LogProb);
  std::vector<ir::ValueId> ins;
  if (n > 0)
    ins.push_back(b.param(ir::Type::vec(static_cast<int32_t>(n)), true, true));

  ir::KernelSite site;
  site.opcode = 0;
  site.n_in = static_cast<uint8_t>(ins.size());
  site.forward = &analytic_fwd;
  site.backward = &analytic_bwd;
  site.scratch_len = n;
  site.udata =
      std::make_shared<AnalyticTarget>(AnalyticTarget{n, std::move(fn)});
  site.stateful = false;
  site.may_throw = true;
  site.primal_read_mask = 0xFF;
  site.adjoint_mask = static_cast<uint8_t>(ins.empty() ? 0 : 1);

  const auto outs =
      b.call_kernel(b.add_site(std::move(site)), ins, {ir::Type::scalar()});
  b.target_add(outs[0]);
  b.set_results({});

  auto p = ir::make_program(m, fn_id, true, false);
  p->kind = ir::ProgramKind::Function;
  if (n > 0) p->ins = {ir::LiveIn{"params", n, true, true}};
  p->has_target = true;

  ModelProgram mp;
  mp.add_slot(n);
  mp.program = std::move(p);
  return Executor(std::move(mp));
}

struct Rows : stan::callbacks::writer {
  std::vector<std::vector<double>> rows;
  void operator()(const std::vector<double>& row) override {
    rows.push_back(row);
  }
};

struct MetricCapture : stan::callbacks::structured_writer {
  using stan::callbacks::structured_writer::write;
  bool has_step = false;
  double step = 0.0;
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

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * 8) == 0);
}

int g_failures = 0;

void check(const std::string& name, bool ok, const std::string& detail = {}) {
  if (ok) return;
  ++g_failures;
  if (detail.empty())
    std::printf("FAIL %s\n", name.c_str());
  else
    std::printf("FAIL %s: %s\n", name.c_str(), detail.c_str());
}

bool compare_nuts(const std::string& label, int64_t n, const TargetFn& fn,
                  const stanli::NutsConfig& cfg,
                  bool verify_depth_effective_5 = false) {
  using stanli::Metric;
  const bool diag = label.rfind("NUTS nondefault+jitter ", 0) == 0;
  auto ours = make_analytic_executor(n, fn);
  auto reference = make_analytic_executor(n, fn);

  stanli::SamplerStats stats;
  stanli::SamplingReport report;
  if (diag) std::printf("[case=%s] before run_nuts\n", label.c_str());
  const auto draws = stanli::run_nuts(ours, cfg, &stats, {}, {}, &report);
  if (diag) {
    const double inv0 = report.inv_metric.empty() ? 0.0 : report.inv_metric[0];
    std::printf("[case=%s] after run_nuts (step=%.17g inv_sz=%zu inv0=%.17g)\n",
                label.c_str(), report.step_size, report.inv_metric.size(),
                inv0);
  }

  stanli::ExtremeExecutorModel model(reference);
  stan::io::empty_var_context init;
  stan::callbacks::interrupt interrupt;
  stan::callbacks::logger logger;
  stan::callbacks::writer init_writer, diagnostic_writer;
  Rows writer;
  MetricCapture captured;

  if (diag) std::printf("[case=%s] before stan_service\n", label.c_str());
  int status = -1;
  if (cfg.metric == Metric::Unit) {
    status = stan::services::sample::hmc_nuts_unit_e_adapt(
        model, init, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.warmup,
        cfg.samples, cfg.thin, cfg.save_warmup, 0, cfg.step_size,
        cfg.stepsize_jitter, cfg.max_depth, cfg.delta, cfg.gamma, cfg.kappa,
        cfg.t0, interrupt, logger, init_writer, writer, diagnostic_writer,
        captured);
  } else if (cfg.metric == Metric::Diag) {
    status = stan::services::sample::hmc_nuts_diag_e_adapt(
        model, init, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.warmup,
        cfg.samples, cfg.thin, cfg.save_warmup, 0, cfg.step_size,
        cfg.stepsize_jitter, cfg.max_depth, cfg.delta, cfg.gamma, cfg.kappa,
        cfg.t0, cfg.init_buffer, cfg.term_buffer, cfg.window, interrupt, logger,
        init_writer, writer, diagnostic_writer, captured);
  } else {
    status = stan::services::sample::hmc_nuts_dense_e_adapt(
        model, init, cfg.seed, cfg.chain_id, cfg.init_radius, cfg.warmup,
        cfg.samples, cfg.thin, cfg.save_warmup, 0, cfg.step_size,
        cfg.stepsize_jitter, cfg.max_depth, cfg.delta, cfg.gamma, cfg.kappa,
        cfg.t0, cfg.init_buffer, cfg.term_buffer, cfg.window, interrupt, logger,
        init_writer, writer, diagnostic_writer, captured);
  }
  if (diag) {
    const double inv0 = captured.inv.empty() ? 0.0 : captured.inv[0];
    std::printf(
        "[case=%s] after stan_service (status=%d step=%.17g inv_sz=%zu "
        "inv0=%.17g)\n",
        label.c_str(), status, captured.step, captured.inv.size(), inv0);
  }

  const int thin = cfg.thin > 0 ? cfg.thin : 1;
  const size_t expected =
      static_cast<size_t>((cfg.samples + thin - 1) / thin) +
      (cfg.save_warmup ? static_cast<size_t>((cfg.warmup + thin - 1) / thin)
                       : 0u);
  if (status != 0 || draws.size() != expected ||
      stats.rows.size() != expected || writer.rows.size() != expected) {
    check(label, false,
          "status=" + std::to_string(status) +
              " rows=" + std::to_string(draws.size()) + "/" +
              std::to_string(writer.rows.size()) +
              " expected=" + std::to_string(expected));
    return false;
  }

  for (size_t r = 0; r < expected; ++r) {
    std::vector<double> row(stats.rows[r].begin(), stats.rows[r].end());
    row.insert(row.end(), draws[r].begin(), draws[r].end());
    if (row.size() != writer.rows[r].size()) {
      check(label, false, "row width mismatch at row " + std::to_string(r));
      return false;
    }
    for (size_t c = 0; c < row.size(); ++c) {
      const double want = writer.rows[r][c];
      if (!std::isfinite(row[c]) || !std::isfinite(want) ||
          std::memcmp(&row[c], &want, sizeof(double)) != 0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "row %zu col %zu: %.17g != %.17g", r, c,
                      row[c], want);
        check(label, false, buf);
        return false;
      }
    }
  }

  if (captured.has_step &&
      std::memcmp(&report.step_size, &captured.step, sizeof(double)) != 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "step_size %.17g != %.17g",
                  report.step_size, captured.step);
    check(label, false, buf);
    return false;
  }
  if (cfg.metric != Metric::Unit &&
      !same_bits(report.inv_metric, captured.inv)) {
    check(label, false, "adapted inv_metric differs from Stan");
    return false;
  }

  if (verify_depth_effective_5) {
    // base_nuts initializes max_depth_ = 5 and ignores set_max_depth(d) for
    // d <= 0. Verify report.n_max_treedepth counts only post-warmup rows with
    // treedepth >= 5, not >= 0.
    const size_t start =
        cfg.save_warmup ? static_cast<size_t>((cfg.warmup + thin - 1) / thin)
                        : 0u;
    int64_t want_sat = 0;
    int64_t saw_lt5 = 0;
    for (size_t r = start; r < stats.rows.size(); ++r) {
      const int td = static_cast<int>(stats.rows[r][3]);
      if (td < 5) ++saw_lt5;
      if (td >= 5) ++want_sat;
    }
    if (saw_lt5 == 0 || report.n_max_treedepth != want_sat) {
      char buf[160];
      std::snprintf(buf, sizeof(buf),
                    "max_depth=0 saturation=%lld want=%lld saw_lt5=%lld",
                    static_cast<long long>(report.n_max_treedepth),
                    static_cast<long long>(want_sat),
                    static_cast<long long>(saw_lt5));
      check(label, false, buf);
      return false;
    }
  }

  std::printf("PASS %s (%zu rows bitwise)\n", label.c_str(), expected);
  return true;
}

// ---- Target log densities (all analytic, exact gradients) -----------------

TargetFn normal_target(double sigma) {
  const double inv_s2 = 1.0 / (sigma * sigma);
  return [inv_s2](const double* q, int64_t n, double* g) {
    double lp = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      lp -= 0.5 * q[i] * q[i] * inv_s2;
      if (g) g[i] = -q[i] * inv_s2;
    }
    return lp;
  };
}

TargetFn neals_funnel_target() {
  // v ~ N(0, 3), x_i ~ N(0, exp(v/2)) for i = 1..n-1
  return [](const double* q, int64_t n, double* g) {
    const double v = q[0];
    const double inv_ev = std::exp(-v);
    double lp = -v * v / 18.0 - 0.5 * static_cast<double>(n - 1) * v;
    double dv = -v / 9.0 - 0.5 * static_cast<double>(n - 1);
    for (int64_t i = 1; i < n; ++i) {
      const double x = q[i];
      lp -= 0.5 * x * x * inv_ev;
      dv += 0.5 * x * x * inv_ev;
      if (g) g[i] = -x * inv_ev;
    }
    if (g) g[0] = dv;
    return lp;
  };
}

TargetFn cauchy_target() {
  return [](const double* q, int64_t n, double* g) {
    double lp = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double d = 1.0 + q[i] * q[i];
      lp -= std::log(d);
      if (g) g[i] = -2.0 * q[i] / d;
    }
    return lp;
  };
}

TargetFn ridge_target(double s0, double s1) {
  const double a = 1.0 / (s0 * s0);
  const double b = 1.0 / (s1 * s1);
  return [a, b](const double* q, int64_t n, double* g) {
    double lp = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double w = (i % 2 == 0) ? a : b;
      lp -= 0.5 * w * q[i] * q[i];
      if (g) g[i] = -w * q[i];
    }
    return lp;
  };
}

TargetFn double_well_target() {
  // lp = -sum((x_i^2 - 4)^2) / 4
  return [](const double* q, int64_t n, double* g) {
    double lp = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double u = q[i] * q[i] - 4.0;
      lp -= 0.25 * u * u;
      if (g) g[i] = -u * q[i];
    }
    return lp;
  };
}

TargetFn correlated_2d_gaussian(double rho, double mx, double my) {
  const double inv_det = 1.0 / (1.0 - rho * rho);
  return [rho, inv_det, mx, my](const double* q, int64_t, double* g) {
    const double x = q[0] - mx;
    const double y = q[1] - my;
    const double lp = -0.5 * inv_det * (x * x - 2.0 * rho * x * y + y * y);
    if (g) {
      g[0] = -inv_det * (x - rho * y);
      g[1] = -inv_det * (y - rho * x);
    }
    return lp;
  };
}

TargetFn rosenbrock_target() {
  // lp = -((1 - x)^2 + 100 * (y - x^2)^2)
  return [](const double* q, int64_t, double* g) {
    const double x = q[0];
    const double y = q[1];
    const double a = 1.0 - x;
    const double b = y - x * x;
    if (g) {
      g[0] = 2.0 * a + 400.0 * x * b;
      g[1] = -200.0 * b;
    }
    return -(a * a + 100.0 * b * b);
  };
}

TargetFn flaky_boundary_target(int mode) {
  // mode 0: NaN, mode 1: -Inf, mode 2: std::domain_error when q[0] > 0.4
  return [mode](const double* q, int64_t n, double* g) {
    if (q[0] > 0.4) {
      if (mode == 0) {
        if (g)
          for (int64_t i = 0; i < n; ++i)
            g[i] = std::numeric_limits<double>::quiet_NaN();
        return std::numeric_limits<double>::quiet_NaN();
      }
      if (mode == 1) {
        if (g)
          for (int64_t i = 0; i < n; ++i) g[i] = 0.0;
        return -std::numeric_limits<double>::infinity();
      }
      throw std::domain_error("out of support");
    }
    double lp = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      lp -= 0.5 * q[i] * q[i];
      if (g) g[i] = -q[i];
    }
    return lp;
  };
}

// ---- Test sections --------------------------------------------------------

void run_nondefault_jitter_three_metrics() {
  using stanli::Metric;
  // 1. All 3 metrics with nondefault adaptation controls + stepsize_jitter.
  for (Metric m : {Metric::Unit, Metric::Diag, Metric::Dense}) {
    stanli::NutsConfig cfg;
    cfg.seed = 20261229;
    cfg.chain_id = 3;
    cfg.metric = m;
    cfg.warmup = 120;
    cfg.samples = 40;
    cfg.delta = 0.95;
    cfg.gamma = 0.12;
    cfg.kappa = 0.6;
    cfg.t0 = 20.0;
    cfg.init_buffer = 30;
    cfg.term_buffer = 20;
    cfg.window = 15;
    cfg.stepsize_jitter = 0.4;
    cfg.max_depth = 8;
    const std::string tag = std::string("NUTS nondefault+jitter ") +
                            (m == Metric::Unit   ? "unit"
                             : m == Metric::Diag ? "diag"
                                                 : "dense");
    compare_nuts(tag, 2, correlated_2d_gaussian(0.75, 0.2, -0.3), cfg);
  }
}

void test_nuts_extreme_parity() {
  using stanli::Metric;
  run_nondefault_jitter_three_metrics();

  // Re-run with true 2D (note above passed n=3; correlated_2d_gaussian uses
  // indices 0,1 so let's test a 2D target explicitly as well).
  {
    stanli::NutsConfig cfg;
    cfg.seed = 777;
    cfg.chain_id = 1;
    cfg.warmup = 100;
    cfg.samples = 30;
    cfg.thin = 3;
    cfg.save_warmup = true;
    cfg.delta = 0.92;
    cfg.gamma = 0.08;
    cfg.kappa = 0.65;
    cfg.t0 = 15.0;
    cfg.init_buffer = 25;
    cfg.term_buffer = 15;
    cfg.window = 20;
    cfg.stepsize_jitter = 0.25;
    cfg.metric = Metric::Dense;
    compare_nuts("NUTS dense thin=3 save_warmup", 2,
                 correlated_2d_gaussian(0.8, 0.5, -0.4), cfg);
  }

  // 2. max_depth = {0, 1, 10} (verifies max_depth=0 uses effective depth 5!).
  for (int md : {0, 1, 10}) {
    stanli::NutsConfig cfg;
    cfg.seed = 4242 + md;
    cfg.chain_id = 1;
    cfg.warmup = 40;
    cfg.samples = 40;
    cfg.max_depth = md;
    cfg.metric = Metric::Diag;
    cfg.init_radius = 1.0;
    compare_nuts("NUTS max_depth=" + std::to_string(md), 3, normal_target(1.0),
                 cfg, md == 0);
  }

  // 3. warmup=0, save_warmup={false, true}, mixmax multi-chain seeding.
  for (bool sw : {false, true}) {
    stanli::NutsConfig cfg;
    cfg.seed = 9001;
    cfg.chain_id = 2;
    cfg.warmup = 0;
    cfg.samples = 25;
    cfg.save_warmup = sw;
    cfg.thin = 2;
    cfg.metric = Metric::Diag;
    compare_nuts(
        std::string("NUTS warmup=0 save_warmup=") + (sw ? "true" : "false"), 3,
        normal_target(1.0), cfg);
  }
  for (int cid = 1; cid <= 4; ++cid) {
    stanli::NutsConfig cfg;
    cfg.seed = 314159;
    cfg.chain_id = cid;
    cfg.warmup = 50;
    cfg.samples = 20;
    cfg.metric = Metric::Diag;
    compare_nuts("NUTS mixmax chain_id=" + std::to_string(cid), 3,
                 normal_target(1.0), cfg);
  }

  // 4. Extreme geometries.
  {
    stanli::NutsConfig cfg;
    cfg.seed = 1234;
    cfg.chain_id = 1;
    cfg.warmup = 80;
    cfg.samples = 40;
    cfg.init_radius = 0.5;
    cfg.max_depth = 8;
    cfg.metric = Metric::Diag;
    compare_nuts("NUTS Neal's funnel", 4, neals_funnel_target(), cfg);
    compare_nuts("NUTS Cauchy", 3, cauchy_target(), cfg);
    compare_nuts("NUTS ill-conditioned ridge", 4, ridge_target(100.0, 0.01),
                 cfg);
    compare_nuts("NUTS double-well", 2, double_well_target(), cfg);
  }

  // 5. NaN / -Inf / domain_error recovery parity.
  for (int mode = 0; mode < 3; ++mode) {
    stanli::NutsConfig cfg;
    cfg.seed = 555 + mode;
    cfg.chain_id = 1;
    cfg.warmup = 60;
    cfg.samples = 40;
    cfg.init_radius = 0.2;
    cfg.max_depth = 6;
    cfg.metric = Metric::Diag;
    const char* name = mode == 0   ? "NUTS NaN boundary"
                       : mode == 1 ? "NUTS -Inf boundary"
                                   : "NUTS domain_error boundary";
    compare_nuts(name, 2, flaky_boundary_target(mode), cfg);
  }
}

void test_pathfinder_pareto_khat_exact_parity() {
  auto stan_khat = [](std::vector<double> lr) -> double {
    const double S = static_cast<double>(lr.size());
    const Eigen::Index M =
        static_cast<Eigen::Index>(std::min(0.2 * S, 3.0 * std::sqrt(S)));
    if (M < 5 || lr.size() <= static_cast<size_t>(M))
      return std::numeric_limits<double>::quiet_NaN();
    std::sort(lr.begin(), lr.end());
    const double max_lr = lr.back();
    const double cutoff = lr[lr.size() - static_cast<size_t>(M) - 1] - max_lr;
    Eigen::ArrayXd tail(M);
    for (Eigen::Index i = 0; i < M; ++i)
      tail(i) =
          lr[lr.size() - static_cast<size_t>(M) + static_cast<size_t>(i)] -
          max_lr;
    return stan::services::psis::internal::psis_smooth_tail(tail, cutoff)
        .second;
  };

  auto check_case = [&](const std::string& label,
                        const std::vector<double>& lr) {
    const double got = stanli::pareto_khat(lr);
    const double want = stan_khat(lr);
    const bool ok = (std::isnan(got) && std::isnan(want)) ||
                    (std::isfinite(got) && std::isfinite(want) &&
                     std::fabs(got - want) <= 1e-12);
    char buf[160];
    std::snprintf(buf, sizeof(buf), "got=%.17g want=%.17g", got, want);
    check("PSIS khat " + label, ok, buf);
    if (ok) std::printf("PASS PSIS khat %s (%.17g)\n", label.c_str(), got);
  };

  std::mt19937 rng(12345);
  std::exponential_distribution<double> exp1(1.0);
  std::cauchy_distribution<double> cauchy(0.0, 1.0);
  std::normal_distribution<double> norm(0.0, 1.0);

  std::vector<double> light(2000), exp_lr(2000), heavy(2000), shifted_hi(2000),
      shifted_lo(2000), gauss_lr(2000);
  for (size_t i = 0; i < 2000; ++i) {
    light[i] = std::log(exp1(rng));
    exp_lr[i] = exp1(rng);
    heavy[i] = std::log(std::fabs(cauchy(rng)) + 1e-12);
    gauss_lr[i] = 2.0 * norm(rng);
    shifted_hi[i] = exp_lr[i] + 500.0;
    shifted_lo[i] = exp_lr[i] - 500.0;
  }

  check_case("log(exp)", light);
  check_case("exp log-ratios", exp_lr);
  check_case("log|Cauchy|", heavy);
  check_case("normal(0,2) log-ratios", gauss_lr);
  check_case("shift +500", shifted_hi);
  check_case("shift -500", shifted_lo);
  const double kh0 = stanli::pareto_khat(exp_lr);
  const double kh_hi = stanli::pareto_khat(shifted_hi);
  const double kh_lo = stanli::pareto_khat(shifted_lo);
  check("PSIS khat shift invariance +500", std::fabs(kh_hi - kh0) <= 1e-12);
  check("PSIS khat shift invariance -500", std::fabs(kh_lo - kh0) <= 1e-12);

  std::vector<double> theta_zero(80, 0.0);
  for (size_t i = 64; i < 79; ++i) theta_zero[i] = std::log(2.0);
  theta_zero[79] = std::log(4.0);
  // Stan's gpdfit evaluates log(-theta/k) at exact theta==0 (0/0 -> NaN),
  // whereas Stanli fills the analytical limit flat_profile =
  // N*(-log(mean_x)-1).
  const double kh_tz = stanli::pareto_khat(theta_zero);
  check("PSIS khat exact theta==0 finite", std::isfinite(kh_tz));
  check("PSIS khat exact theta==0 upstream NaN",
        std::isnan(stan_khat(theta_zero)));
  std::printf("PASS PSIS khat exact theta==0 grid (stanli=%.17g, stan=nan)\n",
              kh_tz);
}

void test_lbfgs_parity() {
  auto run_case = [](const std::string& label, int64_t n, const TargetFn& fn,
                     int history_size, int max_iter, const double* init_pt) {
    auto ours = make_analytic_executor(n, fn);
    auto reference = make_analytic_executor(n, fn);

    stanli::AlgorithmHost host;
    stanli::OptimizeConfig cfg;
    cfg.seed = 42;
    cfg.chain_id = 1;
    cfg.history_size = history_size;
    cfg.iter = max_iter;
    cfg.init = init_pt;
    cfg.init_radius = 0.0;
    cfg.init_alpha = 0.001;
    cfg.tol_obj = 1e-12;
    cfg.tol_rel_obj = 1e4;
    cfg.tol_grad = 1e-8;
    cfg.tol_rel_grad = 1e7;
    cfg.tol_param = 1e-8;
    const stanli::OptimizeResult got = stanli::run_optimize(ours, host, cfg);

    stanli::ExtremeExecutorModel model(reference);
    stan::io::empty_var_context init;
    stan::callbacks::interrupt interrupt;
    stan::callbacks::logger logger;
    stan::callbacks::writer init_writer;
    Rows param_writer;
    const int status =
        stan::services::optimize::lbfgs<stanli::ExtremeExecutorModel, true>(
            model, init, cfg.seed, cfg.chain_id, cfg.init_radius,
            cfg.history_size, cfg.init_alpha, cfg.tol_obj, cfg.tol_rel_obj,
            cfg.tol_grad, cfg.tol_rel_grad, cfg.tol_param, cfg.iter, false, 0,
            interrupt, logger, init_writer, param_writer);

    bool ok =
        (got.return_code == 0 && status == 0 && param_writer.rows.size() == 1 &&
         param_writer.rows[0].size() == static_cast<size_t>(n + 2));
    if (ok) {
      const auto& row = param_writer.rows[0];
      ok &= std::fabs(got.lp - row[0]) <= 1e-10;
      for (int64_t i = 0; i < n; ++i)
        ok &= std::fabs(got.unconstrained[static_cast<size_t>(i)] -
                        row[static_cast<size_t>(i + 2)]) <= 1e-8;
    }
    check(label, ok);
    if (ok) std::printf("PASS %s (lp=%.12g)\n", label.c_str(), got.lp);
  };

  // Note: stan::services::optimize::lbfgs uses empty_var_context +
  // init_radius=0 (starts at origin) so both sides start at the exact same
  // point (0, 0).
  run_case("L-BFGS correlated 2D", 2, correlated_2d_gaussian(0.8, 1.5, -2.0), 5,
           500, nullptr);
  run_case("L-BFGS ill-conditioned ridge", 4, ridge_target(100.0, 0.01), 5,
           1000, nullptr);
  run_case("L-BFGS Rosenbrock (history wrap)", 2, rosenbrock_target(), 5, 2000,
           nullptr);
}

void test_dense_laplace_parity() {
  const int64_t n = 2;
  const auto fn = correlated_2d_gaussian(0.8, 0.5, -0.3);
  auto ours = make_analytic_executor(n, fn);
  auto reference = make_analytic_executor(n, fn);

  const double mode[2] = {0.5, -0.3};
  stanli::AlgorithmHost host;
  stanli::LaplaceConfig cfg;
  cfg.seed = 20261229;
  cfg.draws = 50;
  cfg.jacobian = true;
  cfg.calculate_lp = true;
  const auto got = stanli::run_laplace(ours, host, mode, cfg);

  stanli::ExtremeExecutorModel model(reference);
  Eigen::VectorXd theta_hat(2);
  theta_hat << mode[0], mode[1];
  stan::callbacks::interrupt interrupt;
  stan::callbacks::logger logger;
  Rows sample_writer;
  stan::callbacks::structured_writer hessian_writer;
  const int status = stan::services::laplace_sample<true>(
      model, theta_hat, cfg.draws, cfg.calculate_lp, cfg.seed, 0, interrupt,
      logger, sample_writer, hessian_writer);

  bool ok = (got.return_code == 0 && status == 0 && got.rows() == cfg.draws &&
             sample_writer.rows.size() == static_cast<size_t>(cfg.draws));
  double max_draw_diff = 0.0, max_lp_diff = 0.0, max_lq_diff = 0.0;
  bool all_finite = true, widths_ok = true;
  if (ok) {
    for (int m = 0; m < cfg.draws; ++m) {
      const auto& want = sample_writer.rows[static_cast<size_t>(m)];
      if (want.size() != static_cast<size_t>(2 + n)) {
        widths_ok = false;
        break;
      }
      const double g_lp = got.lp[static_cast<size_t>(m)];
      const double g_lq = got.lp_approx[static_cast<size_t>(m)];
      if (!std::isfinite(g_lp) || !std::isfinite(want[0]) ||
          !std::isfinite(g_lq) || !std::isfinite(want[1])) {
        all_finite = false;
        break;
      }
      max_lp_diff = std::max(max_lp_diff, std::fabs(g_lp - want[0]));
      max_lq_diff = std::max(max_lq_diff, std::fabs(g_lq - want[1]));
      for (int64_t j = 0; j < n; ++j) {
        const double g_v = got.values[static_cast<size_t>(m * n + j)];
        const double w_v = want[static_cast<size_t>(2 + j)];
        if (!std::isfinite(g_v) || !std::isfinite(w_v)) {
          all_finite = false;
          break;
        }
        max_draw_diff = std::max(max_draw_diff, std::fabs(g_v - w_v));
      }
      if (!all_finite) break;
    }
    // Enforces 1e-6 parity tolerance against Stan's laplace_sample.
    ok = widths_ok && all_finite && max_draw_diff <= 1e-6 &&
         max_lp_diff <= 1e-6 && max_lq_diff <= 1e-6;
  }
  char buf[192];
  std::snprintf(buf, sizeof(buf),
                "widths_ok=%d finite=%d max_draw=%.3e max_lp=%.3e max_lq=%.3e "
                "(tol=1e-6)",
                int(widths_ok), int(all_finite), max_draw_diff, max_lp_diff,
                max_lq_diff);
  check("dense Laplace parity", ok, buf);
  if (ok) std::printf("PASS dense Laplace parity (%s)\n", buf);
}

struct PollBoom {};
struct DensityBoom {};

void test_walnuts_exception_and_diagnose_regressions() {
  // 1. P1-1: non-std::exception thrown inside cfg.poll during WALNUTS
  // transition (crossing walnutpie's noexcept boundary).
  {
    std::atomic<int> evals{0};
    std::atomic<bool> slept{false};
    auto ex =
        make_analytic_executor(2, [&](const double* q, int64_t n, double* g) {
          // Sleep once after warmup begins so ThrottledPoll's 100 ms interval
          // expires inside walnutpie's noexcept leapfrog loop.
          if (evals.fetch_add(1, std::memory_order_relaxed) == 20 &&
              !slept.exchange(true)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(120));
          }
          double lp = 0.0;
          for (int64_t i = 0; i < n; ++i) {
            lp -= 0.5 * q[i] * q[i];
            if (g) g[i] = -q[i];
          }
          return lp;
        });

    std::atomic<int> polls{0};
    stanli::WalnutsConfig cfg;
    cfg.seed = 7;
    cfg.warmup = 30;
    cfg.samples = 20;
    cfg.poll = [&]() -> bool {
      if (polls.fetch_add(1, std::memory_order_relaxed) == 1) throw PollBoom{};
      return false;
    };
    bool caught = false;
    try {
      (void)stanli::run_walnuts(ex, cfg);
    } catch (const PollBoom&) {
      caught = true;
    }
    check("WALNUTS P1-1 non-std poll throw", caught);
    if (caught) std::printf("PASS WALNUTS P1-1 non-std poll throw\n");
  }

  // 2. P1-1: non-std::exception thrown inside ex->gradient during WALNUTS
  // transition (crossing walnutpie's noexcept boundary).
  {
    std::atomic<int> evals{0};
    auto ex =
        make_analytic_executor(2, [&](const double* q, int64_t n, double* g) {
          if (evals.fetch_add(1, std::memory_order_relaxed) == 25)
            throw DensityBoom{};
          double lp = 0.0;
          for (int64_t i = 0; i < n; ++i) {
            lp -= 0.5 * q[i] * q[i];
            if (g) g[i] = -q[i];
          }
          return lp;
        });

    stanli::WalnutsConfig cfg;
    cfg.seed = 9;
    cfg.warmup = 30;
    cfg.samples = 20;
    bool caught = false;
    try {
      (void)stanli::run_walnuts(ex, cfg);
    } catch (const DensityBoom&) {
      caught = true;
    }
    check("WALNUTS P1-1 non-std gradient throw", caught);
    if (caught) std::printf("PASS WALNUTS P1-1 non-std gradient throw\n");
  }

  // 3. P1-1: FatalError thrown inside ex->gradient ends the run (not rejected).
  {
    std::atomic<int> evals{0};
    auto ex =
        make_analytic_executor(2, [&](const double* q, int64_t n, double* g) {
          if (evals.fetch_add(1, std::memory_order_relaxed) == 25)
            throw stanli::FatalError("walnuts-fatal");
          double lp = 0.0;
          for (int64_t i = 0; i < n; ++i) {
            lp -= 0.5 * q[i] * q[i];
            if (g) g[i] = -q[i];
          }
          return lp;
        });

    stanli::WalnutsConfig cfg;
    cfg.seed = 11;
    cfg.warmup = 30;
    cfg.samples = 20;
    bool caught = false;
    try {
      (void)stanli::run_walnuts(ex, cfg);
    } catch (const stanli::FatalError& e) {
      caught = std::string(e.what()) == "walnuts-fatal";
    }
    check("WALNUTS P1-1 FatalError rethrown", caught);
    if (caught) std::printf("PASS WALNUTS P1-1 FatalError rethrown\n");
  }

  // 4. P1-2: genuine WALNUTS NaN diagnostic rows through diagnose_draws &
  // diagnostic_report.
  {
    constexpr int64_t kChains = 2;
    constexpr int64_t kDraws = 40;
    constexpr int64_t kParams = 2;
    auto ex = make_analytic_executor(kParams, normal_target(1.0));
    std::vector<double> all_draws;
    std::vector<double> all_stats;
    for (int64_t c = 0; c < kChains; ++c) {
      stanli::WalnutsConfig cfg;
      cfg.seed = 101;
      cfg.chain_id = static_cast<int>(c + 1);
      cfg.warmup = 60;
      cfg.samples = static_cast<int>(kDraws);
      stanli::SamplerStats st;
      const auto draws = stanli::run_walnuts(ex, cfg, &st);
      check("WALNUTS draw count",
            draws.size() == static_cast<size_t>(kDraws) &&
                st.rows.size() == static_cast<size_t>(kDraws));
      for (int64_t i = 0; i < kDraws; ++i) {
        all_draws.insert(all_draws.end(), draws[static_cast<size_t>(i)].begin(),
                         draws[static_cast<size_t>(i)].end());
        all_stats.insert(all_stats.end(),
                         st.rows[static_cast<size_t>(i)].begin(),
                         st.rows[static_cast<size_t>(i)].end());
      }
    }
    const stanli::DrawSet ds{all_draws.data(), kChains, kDraws, kParams};
    const auto fd =
        stanli::diagnose_draws(ds, {"x", "y"}, all_stats.data(), 10);
    check("WALNUTS P1-2 n_divergent == -1", fd.n_divergent == -1);
    check("WALNUTS P1-2 n_max_treedepth == -1", fd.n_max_treedepth == -1);
    check("WALNUTS P1-2 per-chain divergent == -1",
          fd.divergent_by_chain.size() == 2 && fd.divergent_by_chain[0] == -1 &&
              fd.divergent_by_chain[1] == -1);
    check("WALNUTS P1-2 per-chain treedepth == -1",
          fd.max_treedepth_by_chain.size() == 2 &&
              fd.max_treedepth_by_chain[0] == -1 &&
              fd.max_treedepth_by_chain[1] == -1);
    const auto rep = stanli::diagnostic_report(fd);
    check("WALNUTS P1-2 report unavailable >= 2", rep.unavailable >= 2);
    check("WALNUTS P1-2 report says divergent unavailable",
          rep.text.find("Divergent transition counts are unavailable.") !=
              std::string::npos);
    check("WALNUTS P1-2 report says treedepth unavailable",
          rep.text.find("Treedepth saturation counts are unavailable.") !=
              std::string::npos);
    check("WALNUTS P1-2 report does not claim diverged",
          rep.text.find("diverged") == std::string::npos);
    std::printf("PASS WALNUTS P1-2 NaN stats -> unavailable sentinels\n");
  }

  // 5. P1-2: out-of-range finite treedepth and non-finite divergent values.
  {
    const int64_t C = 1, N = 4, P = 1;
    std::vector<double> d{0.1, -0.2, 0.3, -0.1};
    std::vector<double> st(static_cast<size_t>(C * N * stanli::N_SAMPLER_COLS),
                           0.0);
    st[0 * stanli::N_SAMPLER_COLS + stanli::COL_DIVERGENT] =
        std::numeric_limits<double>::infinity();
    st[1 * stanli::N_SAMPLER_COLS + stanli::COL_TREEDEPTH] = 1e30;
    const stanli::DrawSet ds{d.data(), C, N, P};
    const auto fd = stanli::diagnose_draws(ds, {"x"}, st.data(), 10);
    check("diagnose inf divergent -> -1", fd.n_divergent == -1);
    check("diagnose huge treedepth -> -1", fd.n_max_treedepth == -1);
    std::printf("PASS diagnose non-finite/out-of-range guards\n");
  }
}

}  // namespace

#ifdef _WIN32
void crash_print_both(const char* buf) {
  std::fputs(buf, stderr);
  std::fflush(stderr);
  std::fputs(buf, stdout);
  std::fflush(stdout);
}

LONG WINAPI win_crash_filter(EXCEPTION_POINTERS* ep) {
  char buf[2048];
  const EXCEPTION_RECORD* rec = ep->ExceptionRecord;
  const CONTEXT* ctx = ep->ContextRecord;
  const uintptr_t rip =
#if defined(_M_X64) || defined(__x86_64__)
      static_cast<uintptr_t>(ctx->Rip);
#else
      reinterpret_cast<uintptr_t>(rec->ExceptionAddress);
#endif
  const uintptr_t rsp =
#if defined(_M_X64) || defined(__x86_64__)
      static_cast<uintptr_t>(ctx->Rsp);
#else
      0;
#endif
  const uintptr_t rbp =
#if defined(_M_X64) || defined(__x86_64__)
      static_cast<uintptr_t>(ctx->Rbp);
#else
      0;
#endif
  const unsigned long long info0 =
      rec->NumberParameters > 0
          ? static_cast<unsigned long long>(rec->ExceptionInformation[0])
          : 0ULL;
  const unsigned long long info1 =
      rec->NumberParameters > 1
          ? static_cast<unsigned long long>(rec->ExceptionInformation[1])
          : 0ULL;
  std::snprintf(
      buf, sizeof(buf),
      "CRASH code=0x%08lx addr=0x%llx rip=0x%llx rsp=0x%llx rbp=0x%llx "
      "rsp_mod16=%llu nparams=%lu info0=0x%llx info1=0x%llx\n",
      static_cast<unsigned long>(rec->ExceptionCode),
      static_cast<unsigned long long>(
          reinterpret_cast<uintptr_t>(rec->ExceptionAddress)),
      static_cast<unsigned long long>(rip),
      static_cast<unsigned long long>(rsp),
      static_cast<unsigned long long>(rbp),
      static_cast<unsigned long long>(rsp % 16),
      static_cast<unsigned long>(rec->NumberParameters), info0, info1);
  crash_print_both(buf);

  MEMORY_BASIC_INFORMATION mbi{};
  if (VirtualQuery(rec->ExceptionAddress, &mbi, sizeof(mbi)) == sizeof(mbi)) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(mbi.AllocationBase);
    const uintptr_t off =
        reinterpret_cast<uintptr_t>(rec->ExceptionAddress) - base;
    const char* type_str = (mbi.Type == MEM_IMAGE)     ? "MEM_IMAGE"
                           : (mbi.Type == MEM_PRIVATE) ? "MEM_PRIVATE"
                           : (mbi.Type == MEM_MAPPED)  ? "MEM_MAPPED"
                                                       : "OTHER";
    std::snprintf(
        buf, sizeof(buf),
        "VQ type=%s state=0x%lx protect=0x%lx alloc_base=0x%llx off=0x%llx\n",
        type_str, static_cast<unsigned long>(mbi.State),
        static_cast<unsigned long>(mbi.Protect),
        static_cast<unsigned long long>(base),
        static_cast<unsigned long long>(off));
    crash_print_both(buf);

    const bool readable =
        mbi.State == MEM_COMMIT && (mbi.Protect & PAGE_GUARD) == 0 &&
        (mbi.Protect & PAGE_NOACCESS) == 0 &&
        (mbi.Protect &
         (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ |
          PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)) != 0;
    if (readable && rip != 0) {
      const auto* bytes = reinterpret_cast<const unsigned char*>(rip);
      int pos = std::snprintf(buf, sizeof(buf), "INSN16:");
      for (int i = 0; i < 16 && pos < static_cast<int>(sizeof(buf)) - 8; ++i) {
        pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
                             " %02x", bytes[i]);
      }
      if (pos < static_cast<int>(sizeof(buf)) - 2) {
        buf[pos++] = '\n';
        buf[pos] = '\0';
      }
      crash_print_both(buf);
    }
  }

  void* frames[16] = {};
  const USHORT n_frames = CaptureStackBackTrace(0, 16, frames, nullptr);
  std::snprintf(buf, sizeof(buf), "BT n=%u\n", static_cast<unsigned>(n_frames));
  crash_print_both(buf);
  for (USHORT i = 0; i < n_frames; ++i) {
    MEMORY_BASIC_INFORMATION fmbi{};
    const uintptr_t addr = reinterpret_cast<uintptr_t>(frames[i]);
    if (VirtualQuery(frames[i], &fmbi, sizeof(fmbi)) == sizeof(fmbi)) {
      const uintptr_t base = reinterpret_cast<uintptr_t>(fmbi.AllocationBase);
      std::snprintf(buf, sizeof(buf), "  #%u 0x%llx (base=0x%llx +0x%llx)\n",
                    static_cast<unsigned>(i),
                    static_cast<unsigned long long>(addr),
                    static_cast<unsigned long long>(base),
                    static_cast<unsigned long long>(addr - base));
    } else {
      std::snprintf(buf, sizeof(buf), "  #%u 0x%llx\n",
                    static_cast<unsigned>(i),
                    static_cast<unsigned long long>(addr));
    }
    crash_print_both(buf);
  }
  return EXCEPTION_CONTINUE_SEARCH;
}
#endif

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
#ifdef _WIN32
  SetUnhandledExceptionFilter(win_crash_filter);
#endif
  stan::math::ChainableStack ad_stack;
#ifdef _WIN32
  {
    std::printf("=== MODE A (DISABLE_JIT) ===\n");
    _putenv_s("STANLI_DISABLE_JIT", "1");
    _putenv_s("STANLI_JIT_FORCE", "");
    _putenv_s("STANLI_JIT_SYNC", "");
    const int before_a = g_failures;
    run_nondefault_jitter_three_metrics();
    std::printf("=== MODE A DONE (new_failures=%d) ===\n",
                g_failures - before_a);

    std::printf("=== MODE B (JIT_FORCE+SYNC) ===\n");
    _putenv_s("STANLI_DISABLE_JIT", "");
    _putenv_s("STANLI_JIT_FORCE", "1");
    _putenv_s("STANLI_JIT_SYNC", "1");
    const int before_b = g_failures;
    run_nondefault_jitter_three_metrics();
    std::printf("=== MODE B DONE (new_failures=%d) ===\n",
                g_failures - before_b);

    std::printf("=== MODE C (DEFAULT) ===\n");
    _putenv_s("STANLI_DISABLE_JIT", "");
    _putenv_s("STANLI_JIT_FORCE", "");
    _putenv_s("STANLI_JIT_SYNC", "");
    const int before_c = g_failures;
    run_nondefault_jitter_three_metrics();
    std::printf("=== MODE C DONE (new_failures=%d) ===\n",
                g_failures - before_c);
  }
#endif
  std::printf("START NUTS\n");
  test_nuts_extreme_parity();
  std::printf("START Pathfinder\n");
  test_pathfinder_pareto_khat_exact_parity();
  std::printf("START L-BFGS\n");
  test_lbfgs_parity();
  std::printf("START Laplace\n");
  test_dense_laplace_parity();
  std::printf("START WALNUTS\n");
  test_walnuts_exception_and_diagnose_regressions();
  if (g_failures > 0) {
    std::printf("%d failures\n", g_failures);
    return 1;
  }
  std::printf("OK\n");
  return 0;
}
