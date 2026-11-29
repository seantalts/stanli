#include <stanli/bound_transform.hpp>
#include <stanli/program.hpp>

#include <stan/math.hpp>

#include <algorithm>

namespace stanli {
namespace {

// An Eigen first input with shared scalar bounds is checked as one object by
// Stan Math, which names the bad element ("Lower bounded variable[1, 1]");
// per-element bounds or non-Eigen inputs reach the scalar overloads, which
// name nothing.
template <typename T, typename Check>
void check_eigen_input(const Program::Transform& tr, const T* reg,
                       Check&& check) {
  if (tr.eigen == 0 || tr.out_len == 0 || tr.in_len[1] != 1 ||
      (tr.n_in > 2 && tr.in_len[2] != 1))
    return;
  std::vector<double> y(static_cast<size_t>(tr.out_len));
  for (int i = 0; i < tr.out_len; ++i)
    y[static_cast<size_t>(i)] = stan::math::value_of(reg[tr.in[0] + i]);
  const auto bound = [&](int k) { return stan::math::value_of(reg[tr.in[k]]); };
  if (tr.eigen == 1)
    check(Eigen::Map<const Eigen::VectorXd>(y.data(), tr.out_len), bound);
  else if (tr.eigen == 2)
    check(Eigen::Map<const Eigen::RowVectorXd>(y.data(), tr.out_len), bound);
  else
    check(Eigen::Map<const Eigen::MatrixXd>(y.data(), tr.rows,
                                            tr.out_len / tr.rows),
          bound);
}

// The constrain direction of the lower, upper, lower-upper and
// offset-multiplier transforms, with the graph kernels' arithmetic
// (bound_transform.hpp), so a callable transform gives the same bits in an
// island or the interpreter as on the graph. On vars the values and the
// Jacobian are new vars, and one reverse callback runs the kernels' reverse
// pass over their adjoints.
using BoundForward = void (*)(const bound::Args&);
using BoundBackward = void (*)(const bound::Args&, const bound::Adjoints&);

void bound_constrain(const Program::Transform& tr, double* reg,
                     BoundForward forward, BoundBackward) {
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

void bound_constrain(const Program::Transform& tr, stan::math::var* reg,
                     BoundForward forward, BoundBackward backward) {
  using stan::math::var;
  using stan::math::vari;
  using ArenaDoubles = stan::arena_t<std::vector<double>>;
  using ArenaVaris = stan::arena_t<std::vector<vari*>>;
  const int64_t n = tr.out_len;
  const int64_t a_len = tr.in_len[1], b_len = tr.n_in > 2 ? tr.in_len[2] : 0;
  const auto values = [&](int32_t at, int64_t len) {
    ArenaDoubles v(static_cast<size_t>(len));
    for (int64_t i = 0; i < len; ++i) v[i] = reg[at + i].val();
    return v;
  };
  const auto varis = [&](int32_t at, int64_t len) {
    ArenaVaris v(static_cast<size_t>(len));
    for (int64_t i = 0; i < len; ++i) v[i] = reg[at + i].vi_;
    return v;
  };
  ArenaDoubles x = values(tr.in[0], n), a = values(tr.in[1], a_len),
               b = values(tr.n_in > 2 ? tr.in[2] : 0, b_len);
  ArenaVaris x_vi = varis(tr.in[0], n), a_vi = varis(tr.in[1], a_len),
             b_vi = varis(tr.n_in > 2 ? tr.in[2] : 0, b_len);
  ArenaDoubles scratch(static_cast<size_t>(n)), out(static_cast<size_t>(n));
  double jac = 0.0;
  bound::Args c;
  c.n = n;
  c.x = x.data();
  c.a = a.data();
  c.a_len = a_len;
  if (tr.n_in > 2) {
    c.b = b.data();
    c.b_len = b_len;
  }
  c.out = out.data();
  c.jac = &jac;
  c.scratch = scratch.data();
  forward(c);
  ArenaVaris out_vi(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) {
    const var v(out[i]);
    out_vi[i] = v.vi_;
    reg[tr.out + i] = v;
  }
  const var jac_var(jac);
  reg[tr.jac] = jac_var;
  vari* jac_vi = jac_var.vi_;
  const bool has_b = tr.n_in > 2;
  stan::math::reverse_pass_callback([=]() mutable {
    std::vector<double> dout(static_cast<size_t>(n)), dx(x.size(), 0.0),
        da(a.size(), 0.0), db(b.size(), 0.0);
    for (int64_t i = 0; i < n; ++i) dout[i] = out_vi[i]->adj_;
    bound::Args args = c;
    args.x = x.data();
    args.a = a.data();
    args.b = has_b ? b.data() : nullptr;
    args.out = nullptr;
    args.jac = nullptr;
    args.scratch = scratch.data();
    bound::Adjoints adj;
    adj.dout = dout.data();
    adj.jac_adj = jac_vi->adj_;
    adj.x = dx.data();
    adj.a = da.data();
    adj.b = has_b ? db.data() : nullptr;
    backward(args, adj);
    for (size_t i = 0; i < dx.size(); ++i) x_vi[i]->adj_ += dx[i];
    for (size_t i = 0; i < da.size(); ++i) a_vi[i]->adj_ += da[i];
    for (size_t i = 0; i < db.size(); ++i) b_vi[i]->adj_ += db[i];
  });
}

// Stan Math's scalar offset_multiplier_constrain checks each element's
// offset and multiplier, naming neither by index.
template <typename T>
void check_offset_multiplier_elements(const Program::Transform& tr,
                                      const T* reg) {
  for (int i = 0; i < tr.in_len[1]; ++i)
    stan::math::check_finite("offset_multiplier_constrain", "offset",
                             stan::math::value_of(reg[tr.in[1] + i]));
  for (int i = 0; i < tr.in_len[2]; ++i)
    stan::math::check_positive_finite("offset_multiplier_constrain",
                                      "multiplier",
                                      stan::math::value_of(reg[tr.in[2] + i]));
}

template <typename T>
void run_transform(const Program::Transform& tr, T* reg) {
  T lp = 0.0;
  const bool unconstrain = tr.direction == TransformDirection::Unconstrain;
  const auto bound = [&](int k, int i) -> const T& {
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
        bound_constrain(tr, reg, bound::lower_forward, bound::lower_backward);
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
        bound_constrain(tr, reg, bound::upper_forward, bound::upper_backward);
        return;
      }
      for (int i = 0; i < tr.out_len; ++i)
        reg[tr.out + i] = stan::math::ub_free(reg[tr.in[0] + i], bound(1, i));
      break;
    case CallableTransformKind::LowerUpper:
      if (!unconstrain) {
        bound_constrain(tr, reg, bound::lower_upper_forward,
                        bound::lower_upper_backward);
        return;
      }
      for (int i = 0; i < tr.out_len; ++i)
        reg[tr.out + i] =
            stan::math::lub_free(reg[tr.in[0] + i], bound(1, i), bound(2, i));
      break;
    case CallableTransformKind::OffsetMultiplier:
      // Stan Math checks a vector or matrix offset and multiplier whole
      // before it transforms anything, so a message names the element.
      if (tr.eigen != 0) {
        const auto whole = [&](int k, const auto& check) {
          const int n = tr.in_len[k];
          if (n == 1) return check(stan::math::value_of(reg[tr.in[k]]));
          if (n == 0) return;
          std::vector<double> v(static_cast<size_t>(n));
          for (int i = 0; i < n; ++i)
            v[static_cast<size_t>(i)] = stan::math::value_of(reg[tr.in[k] + i]);
          if (tr.eigen == 1)
            check(Eigen::Map<const Eigen::VectorXd>(v.data(), n));
          else if (tr.eigen == 2)
            check(Eigen::Map<const Eigen::RowVectorXd>(v.data(), n));
          else if (tr.rows > 0)
            check(Eigen::Map<const Eigen::MatrixXd>(v.data(), tr.rows,
                                                    n / tr.rows));
        };
        whole(1, [](const auto& mu) {
          stan::math::check_finite("offset_multiplier_constrain", "offset", mu);
        });
        whole(2, [](const auto& sigma) {
          stan::math::check_positive_finite("offset_multiplier_constrain",
                                            "multiplier", sigma);
        });
      }
      if (!unconstrain) {
        if (tr.out_len > 0) check_offset_multiplier_elements(tr, reg);
        bound_constrain(tr, reg, bound::offset_multiplier_forward,
                        bound::offset_multiplier_backward);
        return;
      }
      for (int i = 0; i < tr.out_len; ++i)
        reg[tr.out + i] = stan::math::offset_multiplier_free(
            reg[tr.in[0] + i], bound(1, i), bound(2, i));
      break;
    default: {
      using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
      using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
      if (tr.direction == TransformDirection::Unconstrain) {
        const int free_len = tr.out_len / std::max(tr.batch, 1);
        for (int b = 0; b < tr.batch; ++b) {
          const T* input = reg + tr.in[0] + b * tr.inner_raw;
          T* output = reg + tr.out + b * free_len;
          const auto store = [&](const auto& x) {
            for (int i = 0; i < free_len; ++i) output[i] = x.data()[i];
          };
          Eigen::Map<const Mat> m(input, tr.in_rows, std::max(tr.in_cols, 1));
          Eigen::Map<const Vec> v(input, tr.inner_raw);
          switch (tr.kind) {
            case CallableTransformKind::Ordered:
              store(Vec(stan::math::ordered_free(v)));
              break;
            case CallableTransformKind::PositiveOrdered:
              store(Vec(stan::math::positive_ordered_free(v)));
              break;
            case CallableTransformKind::Simplex:
              store(Vec(stan::math::simplex_free(v)));
              break;
            case CallableTransformKind::UnitVector:
              store(Vec(stan::math::unit_vector_free(v)));
              break;
            case CallableTransformKind::SumToZero:
              if (tr.in_cols)
                store(Mat(stan::math::sum_to_zero_free(Mat(m))));
              else
                store(Vec(stan::math::sum_to_zero_free(Vec(v))));
              break;
            case CallableTransformKind::StochasticColumn:
              store(Mat(stan::math::stochastic_column_free(Mat(m))));
              break;
            case CallableTransformKind::StochasticRow:
              store(Mat(stan::math::stochastic_row_free(Mat(m))));
              break;
            case CallableTransformKind::CholeskyFactorCorr:
              store(Vec(stan::math::cholesky_corr_free(Mat(m))));
              break;
            case CallableTransformKind::CorrMatrix:
              store(Vec(stan::math::corr_matrix_free(Mat(m))));
              break;
            case CallableTransformKind::CovMatrix:
              store(Vec(stan::math::cov_matrix_free(Mat(m))));
              break;
            default:
              store(Vec(stan::math::cholesky_factor_free(Mat(m))));
              break;
          }
        }
        break;
      }
      const int con = tr.out_len / std::max(tr.batch, 1);
      for (int b = 0; b < tr.batch; ++b) {
        const T* input = reg + tr.in[0] + b * tr.inner_raw;
        T* output = reg + tr.out + b * con;
        if (tr.kind == CallableTransformKind::StochasticColumn ||
            tr.kind == CallableTransformKind::StochasticRow ||
            (tr.kind == CallableTransformKind::SumToZero && tr.out_cols)) {
          const int rr = tr.out_rows -
                         (tr.kind == CallableTransformKind::StochasticColumn ||
                          tr.kind == CallableTransformKind::SumToZero);
          const int rc =
              tr.out_cols - (tr.kind == CallableTransformKind::StochasticRow ||
                             tr.kind == CallableTransformKind::SumToZero);
          Eigen::Map<const Mat> y(input, rr, rc);
          Mat x;
          if (tr.kind == CallableTransformKind::StochasticColumn)
            x = stan::math::stochastic_column_constrain(y, lp);
          else if (tr.kind == CallableTransformKind::StochasticRow)
            x = stan::math::stochastic_row_constrain(y, lp);
          else
            x = stan::math::sum_to_zero_constrain(y);
          for (int i = 0; i < con; ++i) output[i] = x.data()[i];
          continue;
        }
        Eigen::Map<const Vec> y(input, tr.inner_raw);
        if (tr.out_cols) {
          Mat x;
          if (tr.kind == CallableTransformKind::CholeskyFactorCorr)
            x = stan::math::cholesky_corr_constrain(y, tr.out_rows, lp);
          else if (tr.kind == CallableTransformKind::CorrMatrix)
            x = stan::math::corr_matrix_constrain(y, tr.out_rows, lp);
          else if (tr.kind == CallableTransformKind::CovMatrix)
            x = stan::math::cov_matrix_constrain(y, tr.out_rows, lp);
          else
            x = stan::math::cholesky_factor_constrain(y, tr.out_rows,
                                                      tr.out_cols, lp);
          for (int i = 0; i < con; ++i) output[i] = x.data()[i];
        } else {
          Vec x;
          if (tr.kind == CallableTransformKind::Ordered)
            x = stan::math::ordered_constrain(y, lp);
          else if (tr.kind == CallableTransformKind::PositiveOrdered)
            x = stan::math::positive_ordered_constrain(y, lp);
          else if (tr.kind == CallableTransformKind::Simplex)
            x = stan::math::simplex_constrain(y, lp);
          else if (tr.kind == CallableTransformKind::UnitVector)
            x = stan::math::unit_vector_constrain(y, lp);
          else
            x = stan::math::sum_to_zero_constrain(y);
          for (int i = 0; i < con; ++i) output[i] = x[i];
        }
      }
      break;
    }
  }
  reg[tr.jac] = lp;
}

}  // namespace

void run_program_transform(const Program::Transform& tr, double* reg) {
  run_transform(tr, reg);
}

void run_program_transform(const Program::Transform& tr, stan::math::var* reg) {
  run_transform(tr, reg);
}

}  // namespace stanli
