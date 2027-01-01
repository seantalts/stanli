// Pure-double BFGS / L-BFGS minimizer reusing Stan's Wolfe line search and
// quasi-Newton update headers without pulling in stan/model/* or stan/math/rev.
#ifndef STANLI_PURE_BFGS_HPP
#define STANLI_PURE_BFGS_HPP

#include <stan/optimization/bfgs_linesearch.hpp>
#include <stan/optimization/bfgs_update.hpp>
#include <stan/optimization/lbfgs_update.hpp>

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace stanli {
namespace pure_opt {

using stan::optimization::CubicInterp;
using stan::optimization::WolfeLineSearch;

enum TerminationCondition {
  TERM_SUCCESS = 0,
  TERM_ABSX = 10,
  TERM_ABSF = 20,
  TERM_RELF = 21,
  TERM_ABSGRAD = 30,
  TERM_RELGRAD = 31,
  TERM_MAXIT = 40,
  TERM_LSFAIL = -1
};

template <typename Scalar = double>
struct ConvergenceOptions {
  size_t maxIts{10000};
  Scalar tolAbsX{1e-8};
  Scalar tolAbsF{1e-12};
  Scalar tolRelF{1e+4};
  Scalar fScale{1.0};
  Scalar tolAbsGrad{1e-8};
  Scalar tolRelGrad{1e+3};
};

template <typename Scalar = double>
struct LSOptions {
  Scalar c1{1e-4};
  Scalar c2{0.9};
  Scalar alpha0{1e-3};
  Scalar minAlpha{1e-12};
  Scalar maxLSIts{20};
  Scalar maxLSRestarts{10};
};

template <typename FunctorType, typename QNUpdateType, typename Scalar = double,
          int DimAtCompile = Eigen::Dynamic>
class BFGSMinimizer {
 public:
  using VectorT = Eigen::Matrix<Scalar, DimAtCompile, 1>;
  using HessianT = Eigen::Matrix<Scalar, DimAtCompile, DimAtCompile>;
  using ls_options_t = LSOptions<Scalar>;
  using convergence_options_t = ConvergenceOptions<Scalar>;

  ls_options_t _ls_opts;
  convergence_options_t _conv_opts;

  QNUpdateType& get_qnupdate() noexcept { return _qn; }
  const QNUpdateType& get_qnupdate() const noexcept { return _qn; }

  const Scalar& curr_f() const noexcept { return _fk; }
  const VectorT& curr_x() const noexcept { return _xk; }
  const VectorT& curr_g() const noexcept { return _gk; }
  const VectorT& curr_p() const noexcept { return _pk; }

  Scalar prev_step_size() const { return _pk_1.norm() * _alphak_1; }

  Scalar rel_grad_norm() const {
    return -_pk.dot(_gk) / std::max(std::fabs(_fk), _conv_opts.fScale);
  }
  Scalar rel_obj_decrease() const {
    return std::fabs(_fk_1 - _fk) /
           std::max(std::fabs(_fk_1),
                    std::max(std::fabs(_fk), _conv_opts.fScale));
  }

  const Scalar& alpha0() const noexcept { return _alpha0; }
  const Scalar& alpha() const noexcept { return _alpha; }
  size_t iter_num() const noexcept { return _itNum; }
  const std::string& note() const noexcept { return _note; }
  const FunctorType& func() const noexcept { return _func; }
  FunctorType& func() noexcept { return _func; }

  std::string get_code_string(int retCode) const noexcept {
    switch (retCode) {
      case TERM_SUCCESS:
        return "Successful step completed";
      case TERM_ABSF:
        return "Convergence detected: absolute change "
               "in objective function was below tolerance";
      case TERM_RELF:
        return "Convergence detected: relative change "
               "in objective function was below tolerance";
      case TERM_ABSGRAD:
        return "Convergence detected: "
               "gradient norm is below tolerance";
      case TERM_RELGRAD:
        return "Convergence detected: relative "
               "gradient magnitude is below tolerance";
      case TERM_ABSX:
        return "Convergence detected: "
               "absolute parameter change was below tolerance";
      case TERM_MAXIT:
        return "Maximum number of iterations hit, "
               "may not be at an optima";
      case TERM_LSFAIL:
        return "Line search failed to achieve a sufficient "
               "decrease, no more progress can be made";
      default:
        return "Unknown termination code";
    }
  }

  template <typename Func>
  explicit BFGSMinimizer(Func&& f) : _func(std::forward<Func>(f)) {}

  template <typename Func, typename LSOpt, typename ConvergeOpt,
            typename QnUpdater>
  BFGSMinimizer(Func&& f, LSOpt&& ls_opt, ConvergeOpt&& conv_opt,
                QnUpdater&& updater)
      : _ls_opts(std::forward<LSOpt>(ls_opt)),
        _conv_opts(std::forward<ConvergeOpt>(conv_opt)),
        _func(std::forward<Func>(f)),
        _qn(std::forward<QnUpdater>(updater)) {}

  template <typename Vec>
  void initialize(const Vec& x0) {
    _gk.resize(x0.size());
    _xk = Eigen::Map<const VectorT>(x0.data(), x0.size());
    int ret = _func(_xk, _fk, _gk);
    if (ret) {
      throw std::runtime_error("Error evaluating initial BFGS point.");
    }
    _pk = -_gk;
    _itNum = 0;
    _note.clear();
  }

  int step() {
    Scalar gradNorm, stepNorm;
    VectorT sk, yk;
    int retCode = 0;
    int resetB = 0;

    _itNum++;

    if (_itNum == 1) {
      resetB = 1;
      _note.clear();
    } else {
      resetB = 0;
      _note.clear();
    }

    while (true) {
      if (resetB) {
        _pk.noalias() = -_gk;
      }

      if (_itNum > 1 && resetB != 2) {
        _alpha0 = _alpha = std::min(
            1.0, 1.01 * CubicInterp(_gk_1.dot(_pk_1), _alphak_1, _fk - _fk_1,
                                    _gk.dot(_pk_1), _ls_opts.minAlpha, 1.0));
      } else {
        _alpha0 = _alpha = _ls_opts.alpha0;
      }

      retCode =
          WolfeLineSearch(_func, _alpha, _xk_1, _fk_1, _gk_1, _pk, _xk, _fk,
                          _gk, _ls_opts.c1, _ls_opts.c2, _ls_opts.minAlpha,
                          _ls_opts.maxLSIts, _ls_opts.maxLSRestarts);
      if (retCode) {
        if (resetB) {
          return TERM_LSFAIL;
        } else {
          resetB = 2;
          _note += "LS failed, Hessian reset";
          continue;
        }
      } else {
        break;
      }
    }

    std::swap(_fk, _fk_1);
    _xk.swap(_xk_1);
    _gk.swap(_gk_1);
    _pk.swap(_pk_1);

    sk.noalias() = _xk - _xk_1;
    yk.noalias() = _gk - _gk_1;

    gradNorm = _gk.norm();
    stepNorm = sk.norm();

    if (resetB) {
      Scalar B0fact = _qn.update(yk, sk, true);
      _pk_1 /= B0fact;
      _alphak_1 = _alpha * B0fact;
    } else {
      _qn.update(yk, sk);
      _alphak_1 = _alpha;
    }
    _qn.search_direction(_pk, _gk);

    if (std::fabs(_fk_1 - _fk) < _conv_opts.tolAbsF) {
      retCode = TERM_ABSF;
    } else if (gradNorm < _conv_opts.tolAbsGrad) {
      retCode = TERM_ABSGRAD;
    } else if (stepNorm < _conv_opts.tolAbsX) {
      retCode = TERM_ABSX;
    } else if (_itNum >= _conv_opts.maxIts) {
      retCode = TERM_MAXIT;
    } else if (rel_obj_decrease() <
               _conv_opts.tolRelF * std::numeric_limits<Scalar>::epsilon()) {
      retCode = TERM_RELF;
    } else if (rel_grad_norm() <
               _conv_opts.tolRelGrad * std::numeric_limits<Scalar>::epsilon()) {
      retCode = TERM_RELGRAD;
    } else {
      retCode = TERM_SUCCESS;
    }

    return retCode;
  }

 protected:
  FunctorType _func;
  VectorT _gk, _gk_1, _xk_1, _xk, _pk, _pk_1;
  Scalar _fk = 0, _fk_1 = 0, _alphak_1 = 0;
  Scalar _alpha = 0, _alpha0 = 0;
  size_t _itNum = 0;
  std::string _note;
  QNUpdateType _qn;
};

// Negative log-density adaptor for a pure-double ExecutorModel (matching
// stan::optimization::ModelAdaptor's return codes and message text).
template <class M>
class ExecutorAdaptor {
 public:
  ExecutorAdaptor(M& model, std::ostream* msgs)
      : _model(&model), _msgs(msgs), _fevals(0) {}

  size_t fevals() const { return _fevals; }

  int operator()(const Eigen::VectorXd& x, double& f) {
    try {
      f = -_model->log_prob_value(x);
    } catch (const std::domain_error& e) {
      if (_msgs) (*_msgs) << e.what() << std::endl;
      return 1;
    }
    if (std::isfinite(f)) return 0;
    if (_msgs)
      *_msgs << "Error evaluating model log probability: "
                "Non-finite function evaluation."
             << std::endl;
    return 2;
  }

  int operator()(const Eigen::VectorXd& x, double& f, Eigen::VectorXd& g) {
    ++_fevals;
    try {
      double lp = 0.0;
      _model->value_and_grad(x, lp, g);
      f = -lp;
    } catch (const std::domain_error& e) {
      if (_msgs) (*_msgs) << e.what() << std::endl;
      return 1;
    }
    for (Eigen::Index i = 0; i < g.size(); ++i) {
      if (!std::isfinite(g[i])) {
        if (_msgs)
          *_msgs << "Error evaluating model log probability: "
                    "Non-finite gradient."
                 << std::endl;
        return 3;
      }
      g[i] = -g[i];
    }
    if (std::isfinite(f)) return 0;
    if (_msgs)
      *_msgs << "Error evaluating model log probability: "
             << "Non-finite function evaluation." << std::endl;
    return 2;
  }

  int df(const Eigen::VectorXd& x, Eigen::VectorXd& g) {
    double f;
    return (*this)(x, f, g);
  }

 private:
  M* _model;
  std::ostream* _msgs;
  size_t _fevals;
};

// Standalone L-BFGS configuration shared by optimize, Pathfinder, and Laplace.
struct LbfgsOptions {
  size_t history_size = 5;
  double init_alpha = 0.001;
  double tol_obj = 1e-12;
  double tol_rel_obj = 1e4;
  double tol_grad = 1e-8;
  double tol_rel_grad = 1e7;
  double tol_param = 1e-8;
  size_t max_iters = 10000;
};

// Independent log-density objective interface matching ExecutorAdaptor<M>.
// Decouples optimize from PathfinderHooks so BFGSMinimizer is instantiated once
// across optimize and Pathfinder.
struct LbfgsObjective {
  std::function<double(const Eigen::VectorXd& q)> log_prob_fn;
  std::function<void(const Eigen::VectorXd& q, double& lp,
                     Eigen::VectorXd& grad)>
      value_and_grad_fn;

  double log_prob_value(const Eigen::VectorXd& q) const {
    return log_prob_fn(q);
  }
  void value_and_grad(const Eigen::VectorXd& q, double& lp,
                      Eigen::VectorXd& grad) const {
    value_and_grad_fn(q, lp, grad);
  }
};

template <typename Optimizer>
inline void configure_lbfgs(Optimizer& opt, const LbfgsOptions& opts) {
  opt.get_qnupdate().set_history_size(opts.history_size);
  opt._ls_opts.alpha0 = opts.init_alpha;
  opt._conv_opts.tolAbsF = opts.tol_obj;
  opt._conv_opts.tolRelF = opts.tol_rel_obj;
  opt._conv_opts.tolAbsGrad = opts.tol_grad;
  opt._conv_opts.tolRelGrad = opts.tol_rel_grad;
  opt._conv_opts.tolAbsX = opts.tol_param;
  opt._conv_opts.maxIts = opts.max_iters;
}

}  // namespace pure_opt
}  // namespace stanli

#endif
