// Running a retained solver callback (an ODE right-hand side, a DAE
// residual, an algebra system or a 1D integrand) as a StanLIR program.
//
// The program (stanlir_lower_mir.hpp, compile_*_callback) takes the packed
// inputs t, y, [y',] theta, x_r and returns f. The solvers call it on
// doubles only. A derivative is a reverse sweep of the program after a
// forward: a vector-Jacobian product is one sweep seeded with the outputs'
// adjoints, and a row of the Jacobian is one sweep with a unit seed
// (jacobian_rows). These are the numbers that Stan Math's solvers took from
// a var evaluation of the callback (one grad() per output row, or one
// grad() with every output's adjoint set), so the solvers give its results.
//
// A CallbackRunner is the state of one activation. It is non-copyable and
// non-movable so that the solvers' C callbacks (CVODES, IDAS, KINSOL) can
// hold a pointer to it for the length of a solve.
#ifndef STANLI_CALLBACK_RUNNER_HPP
#define STANLI_CALLBACK_RUNNER_HPP

#include <stanli/stanlir_runner.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace stanli {

class CallbackRunner {
 public:
  CallbackRunner() = default;
  explicit CallbackRunner(std::shared_ptr<const ir::StanLirProgram> program)
      : program_(std::move(program)) {}
  CallbackRunner(const CallbackRunner&) = delete;
  CallbackRunner& operator=(const CallbackRunner&) = delete;
  CallbackRunner(CallbackRunner&&) = delete;
  CallbackRunner& operator=(CallbackRunner&&) = delete;

  void reset(std::shared_ptr<const ir::StanLirProgram> program) {
    ++bind_gen_;
    program_ = std::move(program);
    runner_.reset();
    forwards = 0;
  }
  void bind(const std::shared_ptr<const ir::StanLirProgram>& program) {
    if (!program_) {
      reset(program);
    } else if (program_.get() != program.get()) {
      throw std::logic_error(
          "CallbackRunner cannot be rebound to a different program");
    }
  }
  uint64_t bind_generation() const { return bind_gen_; }
  explicit operator bool() const { return program_ != nullptr; }
  const ir::StanLirProgram& program() const { return *program_; }
  ir::StanLirRunner& runner() {
    if (!runner_) runner_.emplace(program_);
    return *runner_;
  }

  // The packed input buffer: t, y, y', theta, x_r.
  std::vector<double> in;
  std::vector<double> out;
  std::vector<double> seed;
  std::vector<double> grad;

  // Values only: f(t, y, y', theta, x_r).
  void values(double* f) {
    ++forwards;
    runner().forward_values(in.data(), f);
  }
  // f, with the program's state kept for reverse sweeps (backward).
  void forward(const double* packed, double* f) {
    ++forwards;
    runner().callback_forward(packed, f);
  }
  // One reverse sweep after the latest forward: grad = seeds^T d f / d in.
  void backward(const double* seeds, double* g) {
    runner().callback_backward(seeds, g);
  }
  // Counts the forward runs, so that a sweep can tell whether the program's
  // state is still that of the forward it needs.
  uint64_t forwards = 0;

  // f, and the Jacobian rows d f / d input, as `io` says. The inputs are
  // t, y, [y',] theta and x_r; theta and x_r are present only when they
  // hold values.
  void jacobian(const ir::JacobianIo& io) { runner().callback_jacobian(io); }
  // f at the packed inputs in `in`, then for each output r the row
  // d f[r] / d in, as row(r, grad) with grad over every packed input: one
  // forward and one reverse sweep per output, seeded with the unit vector.
  // This works on any program, also one that has no exact direct Jacobian
  // (jacobian above).
  template <typename Row>
  void jacobian_rows(double* f, Row&& row) {
    const size_t n_out = (size_t)program_->n_outputs();
    forward(in.data(), f);
    seed.assign(n_out, 0.0);
    grad.resize(in.size());
    for (size_t r = 0; r < n_out; ++r) {
      seed[r] = 1.0;
      backward(seed.data(), grad.data());
      seed[r] = 0.0;
      row(r, static_cast<const double*>(grad.data()));
    }
  }
  // Packs t, y, y', theta and x_r into `in` in the program's layout: the
  // first n_y values of y, the first n_yp of yp, the first n_theta of th and
  // the first n_xr of xr. `yp` is null unless the program is a DAE residual;
  // `th` holds at least n_theta values, those past it are lowering's unread
  // placeholders.
  void pack(double t, const double* y, const double* yp, const double* th,
            const double* xr) {
    const ir::CallbackLayout& L = program_->callback;
    const int64_t n_in = program_->n_inputs();
    if (n_in != 1 + L.n_y + L.n_yp + L.n_theta + L.n_xr)
      throw std::logic_error("callback program inputs do not match its layout");
    in.resize((size_t)n_in);
    double* at = in.data();
    *at++ = t;
    for (int64_t i = 0; i < L.n_y; ++i) *at++ = y[i];
    for (int64_t i = 0; i < L.n_yp; ++i) *at++ = yp[i];
    for (int64_t i = 0; i < L.n_theta; ++i) *at++ = th[i];
    for (int64_t i = 0; i < L.n_xr; ++i) *at++ = xr[i];
  }
  // Each input's values in `in`, in order: inputs[p] for p below the
  // program's input count.
  void packed_inputs(const double** inputs) const {
    const double* at = in.data();
    for (const ir::LiveIn& li : program_->ins) {
      *inputs++ = at;
      at += li.len;
    }
  }

 private:
  std::shared_ptr<const ir::StanLirProgram> program_;
  std::optional<ir::StanLirRunner> runner_;
  uint64_t bind_gen_ = 0;
};

// Evaluate the callback into out[0, n_outputs) on doubles: t, y, [y',]
// theta and x_r packed as CallbackRunner::pack says.
template <typename T = double>
void run_callback(CallbackRunner&&, double, const double*, const double*,
                  const double*, const double*, double*) = delete;
template <typename T = double>
void run_callback(const CallbackRunner&&, double, const double*, const double*,
                  const double*, const double*, double*) = delete;

template <typename T = double>
void run_callback(CallbackRunner& cb, double t, const double* y,
                  const double* yp, const double* th, const double* xr,
                  double* out) {
  static_assert(std::is_same_v<T, double>,
                "solver callbacks run on doubles only");
  cb.pack(t, y, yp, th, xr);
  cb.values(out);
}

}  // namespace stanli

#endif
