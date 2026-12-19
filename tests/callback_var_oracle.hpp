// A var call of a retained solver callback, for tests that compare the
// pure-double solver kernels with Stan Math's own var solvers.
//
// The runtime runs callbacks on doubles only (callback_runner.hpp). Stan
// Math's solvers call their functor on vars, under nested autodiff, to take
// a Jacobian (one grad() per output row) or a vector-Jacobian product (one
// grad() with every output's adjoint set). run_callback_var runs the program
// forward once and returns the outputs as vars that share one vari
// (CallbackVjpVari): its chain() is one reverse sweep of the program seeded
// with the outputs' adjoints. This is what the solver kernels ran before
// they became pure double, so a test can call Stan Math's solver with it and
// compare the numbers.
#ifndef STANLI_TESTS_CALLBACK_VAR_ORACLE_HPP
#define STANLI_TESTS_CALLBACK_VAR_ORACLE_HPP

#include <stanli/callback_runner.hpp>

#include <stan/math/rev/core.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace stanli {
namespace testing {

// The outputs of one var call of a callback, as vars that share this vari.
// It is pushed after the outputs, so a reverse pass chains it before them;
// chain() reads the outputs' adjoints as the seed of one reverse sweep and
// adds the sweep's derivatives to the var inputs' adjoints. Everything it
// keeps is in the autodiff arena; the sweep's buffers are the runner's.
class CallbackVjpVari final : public stan::math::vari_base {
 public:
  CallbackVjpVari(CallbackRunner&&, int64_t, int64_t, int64_t) = delete;
  CallbackVjpVari(const CallbackRunner&&, int64_t, int64_t, int64_t) = delete;
  CallbackVjpVari(CallbackRunner& cb, int64_t n_in, int64_t n_out,
                  int64_t n_operands)
      : cb_(cb),
        n_in_(n_in),
        n_out_(n_out),
        n_operands_(n_operands),
        bind_gen_(cb.bind_generation()),
        forward_(cb.forwards),
        in_(alloc<double>(n_in)),
        outputs_(alloc<stan::math::vari*>(n_out)),
        operands_(alloc<stan::math::vari*>(n_operands)),
        index_(alloc<int64_t>(n_operands)) {
    stan::math::ChainableStack::instance_->var_stack_.push_back(this);
  }
  double* in() { return in_; }
  stan::math::vari** outputs() { return outputs_; }
  stan::math::vari** operands() { return operands_; }
  int64_t* index() { return index_; }

  void chain() override {
    if (cb_.bind_generation() != bind_gen_)
      throw std::logic_error(
          "CallbackRunner was reset while a CallbackVjpVari was live");
    cb_.seed.resize((size_t)n_out_);
    cb_.grad.resize((size_t)n_in_);
    cb_.out.resize((size_t)n_out_);
    if (cb_.forwards != forward_) {
      // Another call ran the program since: rerun this call's forward.
      cb_.forward(in_, cb_.out.data());
      forward_ = cb_.forwards;
    }
    for (int64_t r = 0; r < n_out_; ++r)
      cb_.seed[(size_t)r] = outputs_[r]->adj_;
    cb_.backward(cb_.seed.data(), cb_.grad.data());
    for (int64_t k = 0; k < n_operands_; ++k)
      operands_[k]->adj_ += cb_.grad[(size_t)index_[k]];
  }
  void set_zero_adjoint() override {}

 private:
  template <typename X>
  static X* alloc(int64_t n) {
    return stan::math::ChainableStack::instance_->memalloc_.alloc_array<X>(
        (size_t)n);
  }
  CallbackRunner& cb_;
  int64_t n_in_, n_out_, n_operands_;
  uint64_t bind_gen_;
  uint64_t forward_;
  double* in_;
  stan::math::vari** outputs_;
  stan::math::vari** operands_;
  int64_t* index_;
};

template <typename S>
bool is_var_input(const S&) {
  return std::is_same_v<S, stan::math::var>;
}

template <typename S>
double callback_value(const S& x) {
  if constexpr (std::is_same_v<S, stan::math::var>)
    return x.val();
  else
    return static_cast<double>(x);
}

// Evaluate the callback into out[0, n_outputs). T is the result type; the
// inputs may mix doubles and vars. `yp` is null unless the program is a DAE
// residual. `th` holds at least program.callback.n_theta values.
template <typename T, typename TT, typename TY, typename TYP, typename TTh>
void run_callback_var(CallbackRunner&&, const TT&, const TY*, const TYP*,
                      const TTh*, const double*, T*) = delete;
template <typename T, typename TT, typename TY, typename TYP, typename TTh>
void run_callback_var(const CallbackRunner&&, const TT&, const TY*, const TYP*,
                      const TTh*, const double*, T*) = delete;

template <typename T, typename TT, typename TY, typename TYP, typename TTh>
void run_callback_var(CallbackRunner& cb, const TT& t, const TY* y,
                      const TYP* yp, const TTh* th, const double* xr, T* out) {
  const ir::StanLirProgram& p = cb.program();
  const ir::CallbackLayout& L = p.callback;
  const int64_t n_in = p.n_inputs();
  const int64_t n_out = p.n_outputs();
  if (n_in != 1 + L.n_y + L.n_yp + L.n_theta + L.n_xr)
    throw std::logic_error("callback program inputs do not match its layout");
  cb.in.resize((size_t)n_in);
  int64_t at = 0;
  cb.in[(size_t)at++] = callback_value(t);
  for (int64_t i = 0; i < L.n_y; ++i)
    cb.in[(size_t)at++] = callback_value(y[i]);
  for (int64_t i = 0; i < L.n_yp; ++i)
    cb.in[(size_t)at++] = callback_value(yp[i]);
  for (int64_t i = 0; i < L.n_theta; ++i)
    cb.in[(size_t)at++] = callback_value(th[i]);
  for (int64_t i = 0; i < L.n_xr; ++i) cb.in[(size_t)at++] = xr[i];
  if constexpr (std::is_same_v<T, double>) {
    cb.values(out);
  } else {
    // The var inputs, and where each sits in the packed buffer. t never
    // takes a derivative (the program's t input is inactive).
    int64_t n_operands = 0;
    for (int64_t i = 0; i < L.n_y; ++i) n_operands += is_var_input(y[i]);
    for (int64_t i = 0; i < L.n_yp; ++i) n_operands += is_var_input(yp[i]);
    for (int64_t i = 0; i < L.n_theta; ++i) n_operands += is_var_input(th[i]);
    cb.out.resize((size_t)n_out);
    if (n_operands == 0) {
      cb.values(cb.out.data());
      for (int64_t r = 0; r < n_out; ++r) out[r] = T(cb.out[(size_t)r]);
      return;
    }
    cb.forward(cb.in.data(), cb.out.data());
    auto* vjp = new CallbackVjpVari(cb, n_in, n_out, n_operands);
    std::copy(cb.in.begin(), cb.in.end(), vjp->in());
    int64_t k = 0;
    const auto note = [&](const auto& x, int64_t position) {
      if constexpr (std::is_same_v<std::decay_t<decltype(x)>,
                                   stan::math::var>) {
        vjp->operands()[k] = x.vi_;
        vjp->index()[k] = position;
        ++k;
      }
    };
    at = 1;
    for (int64_t i = 0; i < L.n_y; ++i) note(y[i], at++);
    for (int64_t i = 0; i < L.n_yp; ++i) note(yp[i], at++);
    for (int64_t i = 0; i < L.n_theta; ++i) note(th[i], at++);
    for (int64_t r = 0; r < n_out; ++r) {
      auto* o = new stan::math::vari(cb.out[(size_t)r], false);
      vjp->outputs()[r] = o;
      out[r] = stan::math::var(o);
    }
  }
}

}  // namespace testing
}  // namespace stanli

#endif
