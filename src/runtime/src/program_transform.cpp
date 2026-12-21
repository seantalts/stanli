#include <stanli/bound_transform.hpp>
#include <stanli/kernel_call.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
// Some Stan Math headers below call these without including them.
#include <stan/math/prim/fun/eval.hpp>

#include <stan/math/prim/constraint/corr_constrain.hpp>
#include <stan/math/prim/constraint/lb_free.hpp>
#include <stan/math/prim/constraint/lub_free.hpp>
#include <stan/math/prim/constraint/offset_multiplier_free.hpp>
#include <stan/math/prim/constraint/ub_free.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/atanh.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/logit.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/tanh.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>

#include <algorithm>

namespace stanli {
namespace {

// An Eigen first input with shared scalar bounds is checked as one object by
// Stan Math, which names the bad element ("Lower bounded variable[1, 1]");
// per-element bounds or non-Eigen inputs reach the scalar overloads, which
// name nothing.
template <typename Check>
void check_eigen_input(const TransformCall& tr, const double* reg,
                       Check&& check) {
  if (tr.eigen == 0 || tr.out_len == 0 || tr.in_len[1] != 1 ||
      (tr.n_in > 2 && tr.in_len[2] != 1))
    return;
  const double* y = reg + tr.in[0];
  const auto bound = [&](int k) { return reg[tr.in[k]]; };
  if (tr.eigen == 1)
    check(Eigen::Map<const Eigen::VectorXd>(y, tr.out_len), bound);
  else if (tr.eigen == 2)
    check(Eigen::Map<const Eigen::RowVectorXd>(y, tr.out_len), bound);
  else
    check(Eigen::Map<const Eigen::MatrixXd>(y, tr.rows, tr.out_len / tr.rows),
          bound);
}

// The constrain direction of the lower, upper, lower-upper and
// offset-multiplier transforms, with the constraint kernels' arithmetic
// (bound_transform.hpp), so a callable transform gives the same bits as the
// kernels.
using BoundForward = void (*)(const bound::Args&);

void bound_constrain(const TransformCall& tr, double* reg,
                     BoundForward forward) {
  const int64_t n = tr.out_len;
  const auto copy = [&](int32_t at, int64_t len) {
    return std::vector<double>(reg + at, reg + at + len);
  };
  const std::vector<double> x = copy(tr.in[0], n),
                            a = copy(tr.in[1], tr.in_len[1]),
                            b = tr.n_in > 2 ? copy(tr.in[2], tr.in_len[2])
                                            : std::vector<double>();
  std::vector<double> out(static_cast<size_t>(n)), scratch(out.size());
  double jac = 0.0;
  bound::Args c;
  c.n = n;
  c.x = x.data();
  c.a = a.data();
  c.a_len = tr.in_len[1];
  if (tr.n_in > 2) {
    c.b = b.data();
    c.b_len = tr.in_len[2];
  }
  c.out = out.data();
  c.jac = &jac;
  c.scratch = scratch.data();
  forward(c);
  std::copy(out.begin(), out.end(), reg + tr.out);
  reg[tr.jac] = jac;
}

void run_transform(const TransformCall& tr, double* reg) {
  double lp = 0.0;
  const bool unconstrain = tr.direction == TransformDirection::Unconstrain;
  const auto bound = [&](int k, int i) -> const double& {
    return reg[tr.in[k] + (tr.in_len[k] == 1 ? 0 : i)];
  };
  switch (tr.kind) {
    case CallableTransformKind::Lower:
      if (unconstrain)
        check_eigen_input(tr, reg, [](const auto& y, const auto& bound) {
          if (bound(1) != stan::math::NEGATIVE_INFTY)
            stan::math::check_greater_or_equal(
                "lb_free", "Lower bounded variable", y, bound(1));
        });
      if (!unconstrain) {
        bound_constrain(tr, reg, bound::lower_forward);
        return;
      }
      for (int i = 0; i < tr.out_len; ++i)
        reg[tr.out + i] = stan::math::lb_free(reg[tr.in[0] + i], bound(1, i));
      break;
    case CallableTransformKind::Upper:
      if (unconstrain)
        check_eigen_input(tr, reg, [](const auto& y, const auto& bound) {
          if (bound(1) != stan::math::INFTY)
            stan::math::check_less_or_equal("ub_free", "Upper bounded variable",
                                            y, bound(1));
        });
      if (!unconstrain) {
        bound_constrain(tr, reg, bound::upper_forward);
        return;
      }
      for (int i = 0; i < tr.out_len; ++i)
        reg[tr.out + i] = stan::math::ub_free(reg[tr.in[0] + i], bound(1, i));
      break;
    case CallableTransformKind::LowerUpper:
      if (!unconstrain) {
        bound_constrain(tr, reg, bound::lower_upper_forward);
        return;
      }
      for (int i = 0; i < tr.out_len; ++i)
        reg[tr.out + i] =
            stan::math::lub_free(reg[tr.in[0] + i], bound(1, i), bound(2, i));
      break;
    case CallableTransformKind::OffsetMultiplier:
      // Stan Math checks a vector or matrix offset and multiplier whole
      // before it transforms anything, so a message names the element.
      if (tr.eigen != 0)
        bound::check_offset_multiplier(reg + tr.in[1], tr.in_len[1],
                                       reg + tr.in[2], tr.in_len[2],
                                       tr.eigen == 3 ? tr.rows : 0, true);
      if (!unconstrain) {
        if (tr.eigen == 0 && tr.out_len > 0)
          bound::check_offset_multiplier(reg + tr.in[1], tr.in_len[1],
                                         reg + tr.in[2], tr.in_len[2], 0,
                                         false);
        bound_constrain(tr, reg, bound::offset_multiplier_forward);
        return;
      }
      for (int i = 0; i < tr.out_len; ++i)
        reg[tr.out + i] = stan::math::offset_multiplier_free(
            reg[tr.in[0] + i], bound(1, i), bound(2, i));
      break;
    default: {
      structured::Shape s;
      s.batch = tr.batch;
      s.in_rows = tr.in_rows;
      s.in_cols = tr.in_cols;
      s.out_rows = tr.out_rows;
      s.out_cols = tr.out_cols;
      s.inner_in = tr.inner_raw;
      s.is_matrix = tr.matrix;
      if (unconstrain)
        structured::unconstrain_span(tr.kind, s, reg + tr.in[0], reg + tr.out);
      else
        structured::constrain_span(tr.kind, s, reg + tr.in[0], reg + tr.out,
                                   lp);
      break;
    }
  }
  reg[tr.jac] = lp;
}

}  // namespace

void run_transform_call(const TransformCall& tr, double* reg) {
  run_transform(tr, reg);
}

}  // namespace stanli
