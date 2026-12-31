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
    if (!program_ || program_->callback.dyn_args.empty()) {
      runner().forward_values(in.data(), f);
    } else {
      runner().interp().callback_values_dyn(in.data(), dyn_hdr, dyn_theta,
                                            dyn_theta_len,
                                            program_->callback.dyn_args, f);
    }
  }
  // f, with the program's state kept for reverse sweeps (backward).
  void forward(const double* packed, double* f) {
    ++forwards;
    if (!program_ || program_->callback.dyn_args.empty()) {
      runner().callback_forward(packed, f);
    } else {
      runner().interp().callback_forward_dyn(packed, dyn_hdr, dyn_theta,
                                             dyn_theta_len,
                                             program_->callback.dyn_args, f);
    }
  }
  // One reverse sweep after the latest forward: grad = seeds^T d f / d in.
  void backward(const double* seeds, double* g) {
    if (!program_ || program_->callback.dyn_args.empty()) {
      runner().callback_backward(seeds, g);
    } else {
      runner().interp().callback_backward_dyn(seeds, g, dyn_theta_grad, dyn_hdr,
                                              dyn_theta_len,
                                              program_->callback.dyn_args);
    }
  }
  // Dynamic callback argument side-band (all null/0 on static solves).
  const double* dyn_hdr = nullptr;
  const double* dyn_theta = nullptr;
  int64_t dyn_theta_len = 0;
  double* dyn_theta_grad = nullptr;
  std::vector<double> dyn_grad_buf;
  // Unpack a dynamic callback's packed theta buffer
  // [dims_hdr..., static_theta..., dyn_data...] and return the pointer to
  // static_theta (and its total length = raw_len - hdr_len). Returns `raw`
  // unchanged when dyn_args is empty.
  const double* bind_dyn_theta(const double* raw, int64_t raw_len,
                               int64_t* out_len = nullptr) {
    if (!program_ || program_->callback.dyn_args.empty()) {
      dyn_hdr = nullptr;
      dyn_theta = nullptr;
      dyn_theta_len = 0;
      if (out_len) *out_len = raw_len;
      return raw;
    }
    const ir::CallbackLayout& L = program_->callback;
    int64_t hdr_len = 0;
    for (const ir::CallbackArgLayout& a : L.dyn_args) hdr_len += a.rank;
    if (raw_len < hdr_len + L.n_theta)
      throw std::invalid_argument(
          "dynamic callback packed theta buffer is too short");
    dyn_hdr = raw;
    const double* theta = raw + hdr_len;
    const int64_t tlen = raw_len - hdr_len;
    dyn_theta = theta + L.n_theta;
    dyn_theta_len = tlen - L.n_theta;
    if (out_len) *out_len = tlen;
    return theta;
  }
  // Counts the forward runs, so that a sweep can tell whether the program's
  // state is still that of the forward it needs.
  uint64_t forwards = 0;

  // Direct function-pointer fast path for steady-state native callbacks,
  // hoisted once per solve. Empty when unavailable (caller falls back).
  ir::FastCallbackFn fast() {
    if (!program_ || !program_->callback.dyn_args.empty())
      return ir::FastCallbackFn{};
    return runner().fast_callback();
  }

  // Flat-pointer value call via a hoisted FastCallbackFn.
  // Returns true on success; false if `fc` has no plain entry or is stale.
  static inline bool call_values_flat(const ir::FastCallbackFn& fc,
                                      const ir::CallbackLayout& L, double t,
                                      const double* y, const double* yp,
                                      const double* th, const double* xr,
                                      double* out) {
    if (!fc.has_values() || !L.dyn_args.empty()) return false;
    const double* inputs[5] = {&t, y, nullptr, nullptr, nullptr};
    size_t n_inputs = 2;
    if (L.n_yp) inputs[n_inputs++] = yp;
    if (L.n_theta) inputs[n_inputs++] = th;
    if (L.n_xr) inputs[n_inputs++] = xr;
    return fc.values_fn(fc.ctx, inputs, n_inputs, out);
  }

  // Flat-pointer Jacobian call via a hoisted FastCallbackFn, falling back to
  // cb.jacobian(io) when unavailable or stale.
  static inline void call_jac_flat(const ir::FastCallbackFn& fc,
                                   const ir::JacobianIo& io,
                                   CallbackRunner& cb) {
    if (fc.jac_fn && fc.jac_fn(fc.ctx, io)) return;
    cb.jacobian(io);
  }

  // Flat-pointer VJP call (seeds^T d f / d inputs) via a hoisted
  // FastCallbackFn, skipping packing and unused output copy. When `reuse_fwd`
  // is true, reuses the forward values and tape already on the runner. Returns
  // false if unavailable or stale so the caller can fall back.
  static inline bool call_vjp_flat(const ir::FastCallbackFn& fc,
                                   const double* const* inputs,
                                   const double* seeds, double* grad,
                                   bool reuse_fwd = false) {
    if (!fc.has_vjp()) return false;
    return fc.vjp_fn(fc.ctx, inputs, seeds, grad, reuse_fwd);
  }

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
    const ir::CallbackLayout& L = program_->callback;
    if (!L.dyn_args.empty()) {
      dyn_grad_buf.assign(static_cast<size_t>(dyn_theta_len), 0.0);
      dyn_theta_grad = dyn_grad_buf.empty() ? nullptr : dyn_grad_buf.data();
    } else {
      dyn_theta_grad = nullptr;
    }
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
    const int64_t static_in = 1 + L.n_y + L.n_yp + L.n_theta + L.n_xr;
    if (L.dyn_args.empty() && program_->n_inputs() != static_in)
      throw std::logic_error("callback program inputs do not match its layout");
    in.resize((size_t)static_in);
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
