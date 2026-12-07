// Running a retained solver callback (an ODE right-hand side, a DAE
// residual, an algebra system or a 1D integrand) as a StanLIR program.
//
// The program (stanlir_lower_mir.hpp, compile_*_callback) takes the packed
// inputs t, y, [y',] theta, x_r and returns f. The solvers call it on
// doubles, and stan-math's own solvers also call it on vars to take the
// Jacobian under nested autodiff. A var call runs the program forward once
// on the values, then one reverse sweep per output row, and returns each
// output as a precomputed-gradient var over the var inputs. Its derivatives
// are those of the program's own reverse sweep, so the var form and the
// direct (double) Jacobian paths of the solvers give the same numbers.
//
// A CallbackRunner is the state of one activation. Copying one (stan-math
// copies functors) gives the copy a runner of its own; the program is
// immutable and shared.
#ifndef STANLI_CALLBACK_RUNNER_HPP
#define STANLI_CALLBACK_RUNNER_HPP

#include <stanli/stanlir_runner.hpp>

#include <stan/math/rev/core.hpp>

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
  CallbackRunner(const CallbackRunner& other) : program_(other.program_) {}
  CallbackRunner& operator=(const CallbackRunner& other) {
    if (this != &other) {
      program_ = other.program_;
      runner_.reset();
    }
    return *this;
  }
  CallbackRunner(CallbackRunner&&) = default;
  CallbackRunner& operator=(CallbackRunner&&) = default;

  void reset(std::shared_ptr<const ir::StanLirProgram> program) {
    program_ = std::move(program);
    runner_.reset();
  }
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
  void values(double* f) { runner().forward_values(in.data(), f); }

  // f, and the Jacobian rows of the inputs selected by `want`: row r is
  // written to jac + r * n_inputs. Inputs that `want` leaves out are not
  // read back, so their entries are unspecified.
  void jacobian(double* f, double* jac) {
    ir::StanLirRunner& r = runner();
    const int64_t n_in = program_->n_inputs();
    const int64_t n_out = program_->n_outputs();
    r.callback_forward(in.data(), f);
    seed.assign((size_t)n_out, 0.0);
    for (int64_t row = 0; row < n_out; ++row) {
      seed[(size_t)row] = 1.0;
      r.callback_backward(seed.data(), jac + row * n_in);
      seed[(size_t)row] = 0.0;
    }
  }

 private:
  std::shared_ptr<const ir::StanLirProgram> program_;
  std::optional<ir::StanLirRunner> runner_;
};

namespace detail {

template <typename S>
double callback_value(const S& x) {
  if constexpr (std::is_same_v<S, stan::math::var>)
    return x.val();
  else
    return static_cast<double>(x);
}

template <typename S>
void add_operand(std::vector<stan::math::var>& vars, std::vector<int64_t>& at,
                 const S& x, int64_t index) {
  if constexpr (std::is_same_v<S, stan::math::var>) {
    vars.push_back(x);
    at.push_back(index);
  }
}

}  // namespace detail

// Evaluate the callback into out[0, n_outputs). T is the result type; the
// inputs may mix doubles and vars. `yp` is null unless the program is a DAE
// residual. `th` holds at least program.callback.n_theta values; values
// past that are lowering's unread placeholders.
template <typename T, typename TT, typename TY, typename TYP, typename TTh>
void run_callback(CallbackRunner& cb, const TT& t, const TY* y, const TYP* yp,
                  const TTh* th, const double* xr, T* out) {
  const ir::StanLirProgram& p = cb.program();
  const ir::CallbackLayout& L = p.callback;
  const int64_t n_in = p.n_inputs();
  const int64_t n_out = p.n_outputs();
  if (n_in != 1 + L.n_y + L.n_yp + L.n_theta + L.n_xr)
    throw std::logic_error("callback program inputs do not match its layout");
  cb.in.resize((size_t)n_in);
  int64_t at = 0;
  cb.in[(size_t)at++] = detail::callback_value(t);
  for (int64_t i = 0; i < L.n_y; ++i)
    cb.in[(size_t)at++] = detail::callback_value(y[i]);
  for (int64_t i = 0; i < L.n_yp; ++i)
    cb.in[(size_t)at++] = detail::callback_value(yp[i]);
  for (int64_t i = 0; i < L.n_theta; ++i)
    cb.in[(size_t)at++] = detail::callback_value(th[i]);
  for (int64_t i = 0; i < L.n_xr; ++i) cb.in[(size_t)at++] = xr[i];
  if constexpr (std::is_same_v<T, double>) {
    cb.values(out);
  } else {
    // The var inputs, and where each sits in the packed buffer. t never
    // takes a derivative (the program's t input is inactive).
    std::vector<stan::math::var> operands;
    std::vector<int64_t> index;
    at = 1;
    for (int64_t i = 0; i < L.n_y; ++i)
      detail::add_operand(operands, index, y[i], at++);
    for (int64_t i = 0; i < L.n_yp; ++i)
      detail::add_operand(operands, index, yp[i], at++);
    for (int64_t i = 0; i < L.n_theta; ++i)
      detail::add_operand(operands, index, th[i], at++);
    cb.out.resize((size_t)n_out);
    if (operands.empty()) {
      cb.values(cb.out.data());
      for (int64_t r = 0; r < n_out; ++r) out[r] = T(cb.out[(size_t)r]);
      return;
    }
    cb.grad.resize((size_t)(n_out * n_in));
    cb.jacobian(cb.out.data(), cb.grad.data());
    std::vector<double> row(operands.size());
    for (int64_t r = 0; r < n_out; ++r) {
      for (size_t k = 0; k < operands.size(); ++k)
        row[k] = cb.grad[(size_t)(r * n_in + index[k])];
      out[r] =
          stan::math::precomputed_gradients(cb.out[(size_t)r], operands, row);
    }
  }
}

}  // namespace stanli

#endif
