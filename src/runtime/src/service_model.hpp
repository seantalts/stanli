// Pure-double model wrapper for Stanli's services (fixed_param, Laplace,
// ADVI, Pathfinder) over an Executor.
//
// Differs from PureExecutorModel in three ways the services depend on:
//   1. A rejected point throws. ADVI redraws a Monte Carlo sample whose
//      gradient throws; handed -inf with a zero gradient it would keep it.
//   2. write_array draws generated quantities from the SERVICE's generator,
//      between the service's own draws, matching CmdStan's seed stream.
//   3. write_array(include_gq = false) draws nothing.
#ifndef STANLI_SERVICE_MODEL_HPP
#define STANLI_SERVICE_MODEL_HPP

#include <stanli/rejection.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include "service_poll.hpp"

#include <stan/callbacks/logger.hpp>
#include <stan/services/util/create_rng.hpp>

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli {
namespace detail {

// What a run needs from its host besides the executor.
struct ServiceHooks {
  // The CSV columns and the row that fills them, drawing from `rng`. With no
  // row the columns are the unconstrained parameters themselves.
  const std::vector<std::string>* names = nullptr;
  std::function<void(const double* q, double* out, WaRng& rng)> row;
  // Asked about every 100 ms; true stops the run.
  std::function<bool()> poll;
};

class ServiceModel {
 public:
  ServiceModel(Executor& ex, const ServiceHooks& hooks)
      : ex_(&ex), hooks_(&hooks), poll_(&hooks.poll) {}

  Executor& executor() const { return *ex_; }
  size_t num_params_r() const { return static_cast<size_t>(ex_->n_params()); }
  void check_interrupt() const { poll_.check(); }

  double value(const double* q) const {
    check_interrupt();
    const int64_t n = ex_->n_params();
    for (int64_t i = 0; i < n; ++i) ex_->params_data()[i] = q[i];
    return ex_->forward();
  }

  double value_and_gradient(const double* q, double* grad) const {
    check_interrupt();
    const int64_t n = ex_->n_params();
    for (int64_t i = 0; i < n; ++i) ex_->params_data()[i] = q[i];
    return ex_->gradient(grad);
  }

  double log_prob_value(const Eigen::VectorXd& q) const {
    return value(q.data());
  }

  void value_and_grad(const Eigen::VectorXd& x, double& f,
                      Eigen::VectorXd& grad_f) const {
    if (grad_f.size() != x.size()) grad_f.resize(x.size());
    f = value_and_gradient(x.data(), grad_f.data());
  }

  void unconstrained_param_names(std::vector<std::string>& names,
                                 bool /*include_tp*/ = true,
                                 bool /*include_gq*/ = true) const {
    for (int64_t i = 0; i < ex_->n_params(); ++i)
      names.push_back("q." + std::to_string(i + 1));
  }

  // Appends: the services push their own leading columns first.
  void constrained_param_names(std::vector<std::string>& names,
                               bool /*include_tp*/ = true,
                               bool /*include_gq*/ = true) const {
    if (hooks_->names == nullptr || !hooks_->row) {
      unconstrained_param_names(names);
      return;
    }
    names.insert(names.end(), hooks_->names->begin(), hooks_->names->end());
  }

  size_t n_columns() const {
    return hooks_->names != nullptr && hooks_->row ? hooks_->names->size()
                                                   : num_params_r();
  }

  void write_row(stan::rng_t& rng, const double* q, double* out,
                 bool include_gq = true) const {
    if (!include_gq || !hooks_->row) {
      const size_t n = num_params_r();
      for (size_t i = 0; i < n; ++i) out[i] = q[i];
      return;
    }
    check_interrupt();
    // The row draws through a WaRng, which owns its generator. Lend it the
    // service's state for the call and take the advanced state back, on
    // every exit: a rejected row keeps the randomness it consumed.
    struct Lend {
      stan::rng_t& theirs;
      stan::rng_t& ours;
      Lend(stan::rng_t& t, stan::rng_t& o) : theirs(t), ours(o) {
        std::swap(theirs, ours);
      }
      ~Lend() { std::swap(theirs, ours); }
    } lend(rng, scratch_.gen());
    hooks_->row(q, out, scratch_);
  }

  void write_array(stan::rng_t& rng, const Eigen::VectorXd& params_r,
                   Eigen::VectorXd& values, bool include_gq = true) const {
    values.setZero(
        (Eigen::Index)(include_gq ? n_columns() : (size_t)params_r.size()));
    write_row(rng, params_r.data(), values.data(), include_gq);
  }

 private:
  Executor* ex_;
  const ServiceHooks* hooks_;
  mutable WaRng scratch_{0};
  mutable ThrottledPoll poll_;
};

// Level 0 info, 1 warning, 2 error; debug and fatal fold into those.
using LogSink = std::function<void(int level, const std::string& text)>;

class SinkLogger : public stan::callbacks::logger {
 public:
  explicit SinkLogger(const LogSink& sink) : sink_(&sink) {}

  void debug(const std::string&) override {}
  void debug(const std::stringstream&) override {}
  void info(const std::string& m) override { emit(info_level(m), m); }
  void info(const std::stringstream& m) override { info(m.str()); }
  void warn(const std::string& m) override { emit(1, m); }
  void warn(const std::stringstream& m) override { emit(1, m.str()); }
  void error(const std::string& m) override { emit(2, m); }
  void error(const std::stringstream& m) override { emit(2, m.str()); }
  void fatal(const std::string& m) override { emit(2, m); }
  void fatal(const std::stringstream& m) override { emit(2, m.str()); }

  const std::string& errors() const { return errors_; }

 private:
  void emit(int level, const std::string& text) {
    if (level == 2) {
      if (!errors_.empty()) errors_ += "; ";
      errors_ += text;
    }
    if (*sink_) (*sink_)(level, text);
  }

  static int info_level(const std::string& m) {
    return m.rfind("Informational Message", 0) == 0 ? 1 : 0;
  }

  const LogSink* sink_;
  std::string errors_;
};

// Collects the rows a service writes: `leading` service columns, then the
// model's. Throws std::logic_error on width mismatch instead of silently
// dropping rows, and supports checkpoint/rollback for multi-path services.
class RowCollector {
 public:
  struct Checkpoint {
    size_t n_rows = 0;
    size_t lead_size = 0;
    size_t values_size = 0;
  };

  explicit RowCollector(size_t leading) : leading_(leading) {}

  void set_columns(size_t n_columns) { n_columns_ = n_columns; }
  void push(const double* lead, const double* vals, size_t n_vals) {
    if (n_vals != n_columns_)
      throw std::logic_error("RowCollector width mismatch: got " +
                             std::to_string(n_vals) + " values, expected " +
                             std::to_string(n_columns_));
    if (leading_ > 0) lead_.insert(lead_.end(), lead, lead + leading_);
    if (n_vals > 0) values_.insert(values_.end(), vals, vals + n_vals);
    ++n_rows_;
  }

  Checkpoint checkpoint() const noexcept {
    return {n_rows_, lead_.size(), values_.size()};
  }

  void rollback(Checkpoint cp) noexcept {
    n_rows_ = cp.n_rows;
    lead_.resize(cp.lead_size);
    values_.resize(cp.values_size);
  }

  size_t n_columns() const noexcept { return n_columns_; }
  size_t rows() const noexcept { return n_rows_; }
  double lead(size_t i, size_t k) const noexcept {
    return lead_[i * leading_ + k];
  }
  std::vector<double>& values() noexcept { return values_; }

  template <typename OutFn>
  void copy_lead_column(size_t k, size_t start_row, std::vector<double>& dst,
                        OutFn&& transform) const {
    const size_t count = n_rows_ > start_row ? n_rows_ - start_row : 0;
    dst.resize(count);
    for (size_t i = 0; i < count; ++i)
      dst[i] = transform(lead(start_row + i, k));
  }

 private:
  size_t leading_;
  size_t n_columns_ = 0;
  size_t n_rows_ = 0;
  std::vector<double> lead_;
  std::vector<double> values_;
};

template <typename Result, typename Service>
void run_service(Result& out, const SinkLogger& logger, const char* what,
                 Service&& service) {
  try {
    out.return_code = service();
    if (out.return_code != 0)
      out.message = logger.errors().empty() ? std::string(what) + " failed"
                                            : logger.errors();
  } catch (const Interrupted&) {
    out.interrupted = true;
    out.return_code = 0;
  } catch (const std::exception& e) {
    out.return_code = 1;
    out.message = e.what();
  }
}

}  // namespace detail
}  // namespace stanli

#endif
