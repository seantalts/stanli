#include <stanli/eigen_instances.hpp>  // first: see the header

#include <stanli/rng_draw.hpp>

#include <stanli/function_registry.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
// Some Stan Math headers below call these without including them.
#include <stan/math/prim/fun/log1m.hpp>

#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/prob/bernoulli_logit_glm_rng.hpp>
#include <stan/math/prim/prob/bernoulli_logit_rng.hpp>
#include <stan/math/prim/prob/bernoulli_rng.hpp>
#include <stan/math/prim/prob/beta_binomial_rng.hpp>
#include <stan/math/prim/prob/beta_neg_binomial_rng.hpp>
#include <stan/math/prim/prob/beta_proportion_rng.hpp>
#include <stan/math/prim/prob/beta_rng.hpp>
#include <stan/math/prim/prob/binomial_rng.hpp>
#include <stan/math/prim/prob/categorical_logit_rng.hpp>
#include <stan/math/prim/prob/categorical_rng.hpp>
#include <stan/math/prim/prob/cauchy_rng.hpp>
#include <stan/math/prim/prob/chi_square_rng.hpp>
#include <stan/math/prim/prob/dirichlet_multinomial_rng.hpp>
#include <stan/math/prim/prob/dirichlet_rng.hpp>
#include <stan/math/prim/prob/discrete_range_rng.hpp>
#include <stan/math/prim/prob/double_exponential_rng.hpp>
#include <stan/math/prim/prob/exp_mod_normal_rng.hpp>
#include <stan/math/prim/prob/exponential_rng.hpp>
#include <stan/math/prim/prob/frechet_rng.hpp>
#include <stan/math/prim/prob/gamma_rng.hpp>
#include <stan/math/prim/prob/gumbel_rng.hpp>
#include <boost/random/discrete_distribution.hpp>
#include <stan/math/prim/err/hmm_check.hpp>
#include <stan/math/prim/prob/hypergeometric_rng.hpp>
#include <stan/math/prim/prob/inv_chi_square_rng.hpp>
#include <stan/math/prim/prob/inv_gamma_rng.hpp>
#include <stan/math/prim/prob/inv_wishart_cholesky_rng.hpp>
#include <stan/math/prim/prob/inv_wishart_rng.hpp>
#include <stan/math/prim/prob/lkj_corr_cholesky_rng.hpp>
#include <stan/math/prim/prob/lkj_corr_rng.hpp>
#include <stan/math/prim/prob/logistic_rng.hpp>
#include <stan/math/prim/prob/loglogistic_rng.hpp>
#include <stan/math/prim/prob/lognormal_rng.hpp>
#include <stan/math/prim/prob/multi_normal_cholesky_rng.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <stan/math/prim/prob/multi_normal_prec_rng.hpp>
#include <stan/math/prim/prob/multi_normal_rng.hpp>
#include <stan/math/prim/prob/multi_student_t_cholesky_rng.hpp>
#include <stan/math/prim/prob/multi_student_t_rng.hpp>
#include <stan/math/prim/prob/multinomial_logit_rng.hpp>
#include <stan/math/prim/prob/multinomial_rng.hpp>
#include <stan/math/prim/prob/neg_binomial_2_log_rng.hpp>
#include <stan/math/prim/prob/neg_binomial_2_rng.hpp>
#include <stan/math/prim/prob/neg_binomial_rng.hpp>
#include <stan/math/prim/prob/normal_rng.hpp>
#include <stan/math/prim/prob/ordered_logistic_rng.hpp>
#include <stan/math/prim/prob/ordered_probit_rng.hpp>
#include <stan/math/prim/prob/pareto_rng.hpp>
#include <stan/math/prim/prob/pareto_type_2_rng.hpp>
#include <stan/math/prim/prob/poisson_binomial_rng.hpp>
#include <stan/math/prim/prob/poisson_log_rng.hpp>
#include <stan/math/prim/prob/poisson_rng.hpp>
#include <stan/math/prim/prob/rayleigh_rng.hpp>
#include <stan/math/prim/prob/scaled_inv_chi_square_rng.hpp>
#include <stan/math/prim/prob/skew_double_exponential_rng.hpp>
#include <stan/math/prim/prob/skew_normal_rng.hpp>
#include <stan/math/prim/prob/std_normal_rng.hpp>
#include <stan/math/prim/prob/student_t_rng.hpp>
#include <stan/math/prim/prob/uniform_rng.hpp>
#include <stan/math/prim/prob/von_mises_rng.hpp>
#include <stan/math/prim/prob/weibull_rng.hpp>
#include <stan/math/prim/prob/wishart_cholesky_rng.hpp>
#include <stan/math/prim/prob/wishart_rng.hpp>
#include <stan/math/prim/prob/yule_simon_rng.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <limits>
#include <type_traits>
#include <utility>

namespace stanli {

const ScalarRng* scalar_rng_family(const std::string& name) {
  // The unified FunctionSpec registry owns the name-to-family mapping; the
  // enum-keyed arity and integer-result helpers below stay the single
  // statement of each family's properties, which registration reuses.
  const FunctionSpec* spec = function_spec(name, FunctionFamily::Builtin);
  if (spec == nullptr || spec->builtin() == nullptr ||
      spec->builtin()->shape != BuiltinShapePolicy::Rng)
    return nullptr;
  return &spec->builtin()->rng;
}

size_t scalar_rng_arity(ScalarRng family) {
  switch (family) {
    case ScalarRng::StdNormal:
      return 0;
    case ScalarRng::ChiSquare:
    case ScalarRng::PoissonLog:
    case ScalarRng::Bernoulli:
    case ScalarRng::Exponential:
    case ScalarRng::Poisson:
    case ScalarRng::BernoulliLogit:
    case ScalarRng::YuleSimon:
    case ScalarRng::InvChiSquare:
    case ScalarRng::Rayleigh:
      return 1;
    case ScalarRng::Uniform:
    case ScalarRng::Normal:
    case ScalarRng::Lognormal:
    case ScalarRng::Binomial:
    case ScalarRng::Gumbel:
    case ScalarRng::Gamma:
    case ScalarRng::InvGamma:
    case ScalarRng::Beta:
    case ScalarRng::Cauchy:
    case ScalarRng::DoubleExponential:
    case ScalarRng::Logistic:
    case ScalarRng::Weibull:
    case ScalarRng::NegBinomial2:
    case ScalarRng::NegBinomial2Log:
    case ScalarRng::BetaProportion:
    case ScalarRng::DiscreteRange:
    case ScalarRng::Frechet:
    case ScalarRng::Loglogistic:
    case ScalarRng::NegBinomial:
    case ScalarRng::Pareto:
    case ScalarRng::ScaledInvChiSquare:
    case ScalarRng::VonMises:
      return 2;
    case ScalarRng::BetaBinomial:
    case ScalarRng::StudentT:
    case ScalarRng::BetaNegBinomial:
    case ScalarRng::ExpModNormal:
    case ScalarRng::ParetoType2:
    case ScalarRng::SkewDoubleExponential:
    case ScalarRng::SkewNormal:
      return 3;
  }
  throw std::logic_error("unknown scalar RNG family");
}

bool scalar_rng_is_int(ScalarRng family) {
  switch (family) {
    case ScalarRng::PoissonLog:
    case ScalarRng::Bernoulli:
    case ScalarRng::Poisson:
    case ScalarRng::BernoulliLogit:
    case ScalarRng::Binomial:
    case ScalarRng::BetaBinomial:
    case ScalarRng::NegBinomial2:
    case ScalarRng::NegBinomial2Log:
    case ScalarRng::YuleSimon:
    case ScalarRng::BetaNegBinomial:
    case ScalarRng::DiscreteRange:
    case ScalarRng::NegBinomial:
      return true;
    default:
      return false;
  }
}

unsigned scalar_rng_int_arguments(ScalarRng family) {
  switch (family) {
    case ScalarRng::Binomial:
    case ScalarRng::BetaBinomial:
      return 1;
    case ScalarRng::DiscreteRange:
      return 3;
    default:
      return 0;
  }
}

namespace {
// Route every scalar/container RNG call through a single all-container Stan
// Math instantiation per family instead of 2^N combinatorial overloads. Scalar
// arguments are broadcast to the container length (zero-alloc Eigen::Map when
// all args are scalar or non-scalar); on the cold std::domain_error path, the
// "[<index>]" suffix is stripped only when the failing parameter was scalar.
using RealMap = Eigen::Map<const Eigen::VectorXd>;

struct RngBroadcast {
  size_t len = 1;
  bool all_scalar = true;
  bool has_scalar = false;
  bool all_empty = false;
};

RngBroadcast compute_rng_broadcast(const RngArgument* args, size_t nargs) {
  RngBroadcast b;
  bool have_nonempty = false;
  for (size_t k = 0; k < nargs; ++k) {
    if (args[k].scalar) {
      b.has_scalar = true;
    } else {
      b.all_scalar = false;
      if (args[k].size != 0 && !have_nonempty) {
        b.len = args[k].size;
        have_nonempty = true;
      }
    }
  }
  if (!b.all_scalar && !have_nonempty) {
    b.len = 0;
    b.all_empty = true;
  }
  return b;
}

struct RngRealVec {
  std::vector<double> storage;
  RealMap view{nullptr, 0};

  RngRealVec() = default;
  RngRealVec(const RngArgument& arg, size_t scalar_len) {
    if (arg.scalar) {
      if (scalar_len == 0) {
        new (&view) RealMap(nullptr, 0);
      } else if (scalar_len == 1) {
        new (&view) RealMap(arg.data, 1);
      } else {
        storage.assign(scalar_len, arg.data[0]);
        new (&view)
            RealMap(storage.data(), static_cast<Eigen::Index>(scalar_len));
      }
    } else {
      new (&view) RealMap(arg.data, static_cast<Eigen::Index>(arg.size));
    }
  }
};

std::vector<int> make_rng_int_vec(const RngArgument& arg, size_t scalar_len) {
  if (arg.scalar)
    return std::vector<int>(scalar_len, static_cast<int>(arg.data[0]));
  std::vector<int> out(arg.size);
  for (size_t i = 0; i < arg.size; ++i) out[i] = static_cast<int>(arg.data[i]);
  return out;
}

struct RngErrorInfo {
  const char* fn;
  const char* names[3];
};

RngErrorInfo rng_error_info(ScalarRng family) {
  switch (family) {
    case ScalarRng::StdNormal:
      return {"std_normal_rng", {nullptr, nullptr, nullptr}};
    case ScalarRng::ChiSquare:
      return {"chi_square_rng",
              {"Degrees of freedom parameter", nullptr, nullptr}};
    case ScalarRng::PoissonLog:
      return {"poisson_log_rng", {"Log rate parameter", nullptr, nullptr}};
    case ScalarRng::Bernoulli:
      return {"bernoulli_rng", {"Probability parameter", nullptr, nullptr}};
    case ScalarRng::Exponential:
      return {"exponential_rng", {"Inverse scale parameter", nullptr, nullptr}};
    case ScalarRng::Poisson:
      return {"poisson_rng", {"Rate parameter", nullptr, nullptr}};
    case ScalarRng::BernoulliLogit:
      return {"bernoulli_logit_rng",
              {"Logit transformed probability parameter", nullptr, nullptr}};
    case ScalarRng::YuleSimon:
      return {"yule_simon_rng", {"Shape parameter", nullptr, nullptr}};
    case ScalarRng::InvChiSquare:
      return {"inv_chi_square_rng",
              {"Degrees of freedom parameter", nullptr, nullptr}};
    case ScalarRng::Rayleigh:
      return {"rayleigh_rng", {"Scale parameter", nullptr, nullptr}};
    case ScalarRng::Uniform:
      return {"uniform_rng",
              {"Lower bound parameter", "Upper bound parameter", nullptr}};
    case ScalarRng::Normal:
      return {"normal_rng", {"Location parameter", "Scale parameter", nullptr}};
    case ScalarRng::Lognormal:
      return {"lognormal_rng",
              {"Location parameter", "Scale parameter", nullptr}};
    case ScalarRng::Binomial:
      return {"binomial_rng",
              {"Population size parameter", "Probability parameter", nullptr}};
    case ScalarRng::Gumbel:
      return {"gumbel_rng", {"Location parameter", "Scale parameter", nullptr}};
    case ScalarRng::Gamma:
      return {"gamma_rng",
              {"Shape parameter", "Inverse scale parameter", nullptr}};
    case ScalarRng::InvGamma:
      return {"inv_gamma_rng", {"Shape parameter", "Scale parameter", nullptr}};
    case ScalarRng::Beta:
      return {"beta_rng",
              {"First shape parameter", "Second shape parameter", nullptr}};
    case ScalarRng::Cauchy:
      return {"cauchy_rng", {"Location parameter", "Scale parameter", nullptr}};
    case ScalarRng::DoubleExponential:
      return {"double_exponential_rng",
              {"Location parameter", "Scale parameter", nullptr}};
    case ScalarRng::Logistic:
      return {"logistic_rng",
              {"Location parameter", "Scale parameter", nullptr}};
    case ScalarRng::Weibull:
      return {"weibull_rng", {"Shape parameter", "Scale parameter", nullptr}};
    case ScalarRng::NegBinomial2:
      return {"neg_binomial_2_rng",
              {"Location parameter", "Precision parameter", nullptr}};
    case ScalarRng::NegBinomial2Log:
      return {
          "neg_binomial_2_log_rng",
          {"Log-location parameter", "Inverse dispersion parameter", nullptr}};
    case ScalarRng::BetaProportion:
      return {"beta_proportion_rng",
              {"Location parameter", "Precision parameter", nullptr}};
    case ScalarRng::DiscreteRange:
      return {"discrete_range_rng",
              {nullptr, "Upper bound parameter", nullptr}};
    case ScalarRng::Frechet:
      return {"frechet_rng", {"Shape parameter", "Scale parameter", nullptr}};
    case ScalarRng::Loglogistic:
      return {"loglogistic_rng",
              {"Scale parameter", "Shape parameter", nullptr}};
    case ScalarRng::NegBinomial:
      return {"neg_binomial_rng",
              {"Shape parameter", "Inverse scale parameter", nullptr}};
    case ScalarRng::Pareto:
      return {"pareto_rng", {"Scale parameter", "Shape parameter", nullptr}};
    case ScalarRng::ScaledInvChiSquare:
      return {"scaled_inv_chi_square_rng",
              {"Degrees of freedom parameter", "Scale parameter", nullptr}};
    case ScalarRng::VonMises:
      return {"von_mises_rng",
              {"Location parameter", "Scale parameter", nullptr}};
    case ScalarRng::BetaBinomial:
      return {"beta_binomial_rng",
              {"Population size parameter", "First prior sample size parameter",
               "Second prior sample size parameter"}};
    case ScalarRng::StudentT:
      return {"student_t_rng",
              {"Degrees of freedom parameter", "Location parameter",
               "Scale parameter"}};
    case ScalarRng::BetaNegBinomial:
      return {"beta_neg_binomial_rng",
              {"Number of successes parameter", "Prior success parameter",
               "Prior failure parameter"}};
    case ScalarRng::ExpModNormal:
      return {"exp_mod_normal_rng",
              {"Location parameter", "Scale parameter", "Inv_scale parameter"}};
    case ScalarRng::ParetoType2:
      return {"pareto_type_2_rng",
              {"Location parameter", "Scale parameter", "Shape parameter"}};
    case ScalarRng::SkewDoubleExponential:
      return {"skew_double_exponential_rng",
              {"Location parameter", "Scale parameter", "Skewness parameter"}};
    case ScalarRng::SkewNormal:
      return {"skew_normal_rng",
              {"Location parameter", "Scale parameter", "Shape parameter"}};
  }
  return {"", {nullptr, nullptr, nullptr}};
}

void check_rng_three_arg_sizes(const RngArgument* args, const char* fn,
                               const char* const* cs_names) {
  size_t ns[3];
  size_t count = 0;
  for (size_t k = 0; k < 3; ++k) {
    if (!args[k].scalar) ns[count++] = k;
  }
  if (count != 2) return;
  const size_t i = ns[0], j = ns[1];
  if (args[i].size != args[j].size) {
    stan::math::check_consistent_sizes(
        fn, cs_names[i],
        RealMap(args[i].data, static_cast<Eigen::Index>(args[i].size)),
        cs_names[j],
        RealMap(args[j].data, static_cast<Eigen::Index>(args[j].size)));
  }
}

void check_rng_broadcast_sizes(ScalarRng family, const RngArgument* args,
                               size_t nargs, bool has_scalar) {
  if (nargs != 3 || !has_scalar) return;
  switch (family) {
    case ScalarRng::StudentT: {
      static constexpr const char* kNames[3] = {"Degrees of freedom parameter",
                                                "Location parameter",
                                                "Scale Parameter"};
      return check_rng_three_arg_sizes(args, "student_t_rng", kNames);
    }
    case ScalarRng::BetaNegBinomial: {
      static constexpr const char* kNames[3] = {"Number of successes parameter",
                                                "Prior success parameter",
                                                "Prior failure parameter"};
      return check_rng_three_arg_sizes(args, "beta_neg_binomial_rng", kNames);
    }
    case ScalarRng::ExpModNormal: {
      static constexpr const char* kNames[3] = {
          "Location parameter", "Scale Parameter", "Inv_scale Parameter"};
      return check_rng_three_arg_sizes(args, "exp_mod_normal_rng", kNames);
    }
    case ScalarRng::ParetoType2: {
      static constexpr const char* kNames[3] = {
          "Location parameter", "Scale Parameter", "Shape Parameter"};
      return check_rng_three_arg_sizes(args, "pareto_type_2_rng", kNames);
    }
    case ScalarRng::SkewDoubleExponential: {
      static constexpr const char* kNames[3] = {
          "Location parameter", "Scale Parameter", "Skewness Parameter"};
      return check_rng_three_arg_sizes(args, "skew_double_exponential_rng",
                                       kNames);
    }
    case ScalarRng::SkewNormal: {
      static constexpr const char* kNames[3] = {
          "Location parameter", "Scale Parameter", "Shape Parameter"};
      return check_rng_three_arg_sizes(args, "skew_normal_rng", kNames);
    }
    default:
      return;
  }
}

[[gnu::noinline, gnu::cold]] [[noreturn]] void rethrow_normalized_rng_error(
    const std::domain_error& e, ScalarRng family, const RngArgument* args,
    size_t nargs, bool all_scalar) {
  const RngErrorInfo info = rng_error_info(family);
  std::string msg = e.what();
  const std::string prefix = std::string(info.fn) + ": ";
  if (msg.rfind(prefix, 0) == 0) {
    for (size_t k = 0; k < nargs; ++k) {
      if (!args[k].scalar || info.names[k] == nullptr) continue;
      const std::string needle = prefix + info.names[k] + "[";
      if (msg.rfind(needle, 0) != 0) continue;
      const size_t close = msg.find(']', needle.size());
      if (close != std::string::npos && close > needle.size() &&
          std::all_of(
              msg.begin() + static_cast<ptrdiff_t>(needle.size()),
              msg.begin() + static_cast<ptrdiff_t>(close),
              [](unsigned char ch) { return ch >= '0' && ch <= '9'; })) {
        msg.erase(needle.size() - 1, close - needle.size() + 2);
        throw std::domain_error(msg);
      }
    }
  }
  // When every argument is scalar, nested Stan Math RNG calls (e.g.
  // neg_binomial_rng inside yule_simon_rng or beta_neg_binomial_rng) also
  // see 1-element views, so strip their "[1]" before " is ".
  if (all_scalar) {
    const size_t pos = msg.find("[1] is ");
    if (pos != std::string::npos) {
      msg.erase(pos, 3);
      throw std::domain_error(msg);
    }
  }
  throw e;
}

template <class T>
void copy_rng_result(const T& result, double* output, size_t size) {
  if constexpr (std::is_arithmetic_v<T>) {
    if (size != 1) throw std::logic_error("RNG output size mismatch");
    output[0] = static_cast<double>(result);
  } else {
    if (result.size() != size)
      throw std::logic_error("RNG output size mismatch");
    std::copy(result.begin(), result.end(), output);
  }
}
}  // namespace

void container_rng_draw(ScalarRng family, const RngArgument* args, size_t nargs,
                        double* output, size_t output_size, WaRng& rng) {
  if (nargs != scalar_rng_arity(family) || (nargs != 0 && args == nullptr) ||
      (output_size != 0 && output == nullptr))
    throw std::logic_error("malformed container RNG arguments");
  for (size_t k = 0; k < nargs; ++k)
    if ((args[k].scalar && args[k].size != 1) ||
        (args[k].size != 0 && args[k].data == nullptr))
      throw std::logic_error("malformed container RNG argument");
  auto& g = rng.gen();
  const auto draw = [&](const auto& result) {
    copy_rng_result(result, output, output_size);
  };
  const RngBroadcast bc = compute_rng_broadcast(args, nargs);
  check_rng_broadcast_sizes(family, args, nargs, bc.has_scalar);
  const auto rv = [&](size_t k, size_t slen) {
    return RngRealVec(args[k], slen);
  };
  const auto r1 = [&](size_t k) { return rv(k, bc.len); };
  const auto i1 = [&](size_t k) { return make_rng_int_vec(args[k], bc.len); };
  namespace m = stan::math;
  try {
    switch (family) {
      case ScalarRng::StdNormal:
        return draw(m::std_normal_rng(g));
      case ScalarRng::ChiSquare:
        return draw(m::chi_square_rng(r1(0).view, g));
      case ScalarRng::PoissonLog:
        return draw(m::poisson_log_rng(r1(0).view, g));
      case ScalarRng::Bernoulli:
        return draw(m::bernoulli_rng(r1(0).view, g));
      case ScalarRng::Exponential:
        return draw(m::exponential_rng(r1(0).view, g));
      case ScalarRng::Poisson:
        return draw(m::poisson_rng(r1(0).view, g));
      case ScalarRng::BernoulliLogit:
        return draw(m::bernoulli_logit_rng(r1(0).view, g));
      case ScalarRng::YuleSimon:
        return draw(m::yule_simon_rng(r1(0).view, g));
      case ScalarRng::InvChiSquare:
        return draw(m::inv_chi_square_rng(r1(0).view, g));
      case ScalarRng::Rayleigh:
        return draw(m::rayleigh_rng(r1(0).view, g));
      case ScalarRng::Uniform: {
        const auto a = r1(0), b = r1(1);
        return draw(m::uniform_rng(a.view, b.view, g));
      }
      case ScalarRng::Normal: {
        const auto a = r1(0), b = r1(1);
        return draw(m::normal_rng(a.view, b.view, g));
      }
      case ScalarRng::Lognormal: {
        const auto a = r1(0), b = r1(1);
        return draw(m::lognormal_rng(a.view, b.view, g));
      }
      case ScalarRng::Binomial: {
        const auto a = i1(0);
        const auto b = r1(1);
        return draw(m::binomial_rng(a, b.view, g));
      }
      case ScalarRng::Gumbel: {
        const auto a = r1(0), b = r1(1);
        return draw(m::gumbel_rng(a.view, b.view, g));
      }
      case ScalarRng::Gamma: {
        const auto a = r1(0), b = r1(1);
        return draw(m::gamma_rng(a.view, b.view, g));
      }
      case ScalarRng::InvGamma: {
        const auto a = r1(0), b = r1(1);
        return draw(m::inv_gamma_rng(a.view, b.view, g));
      }
      case ScalarRng::Beta: {
        const auto a = r1(0), b = r1(1);
        return draw(m::beta_rng(a.view, b.view, g));
      }
      case ScalarRng::Cauchy: {
        const auto a = r1(0), b = r1(1);
        return draw(m::cauchy_rng(a.view, b.view, g));
      }
      case ScalarRng::DoubleExponential: {
        const auto a = r1(0), b = r1(1);
        return draw(m::double_exponential_rng(a.view, b.view, g));
      }
      case ScalarRng::Logistic: {
        const auto a = r1(0), b = r1(1);
        return draw(m::logistic_rng(a.view, b.view, g));
      }
      case ScalarRng::Weibull: {
        const auto a = r1(0), b = r1(1);
        return draw(m::weibull_rng(a.view, b.view, g));
      }
      case ScalarRng::NegBinomial2: {
        const auto a = r1(0), b = r1(1);
        return draw(m::neg_binomial_2_rng(a.view, b.view, g));
      }
      case ScalarRng::NegBinomial2Log: {
        const auto a = r1(0), b = r1(1);
        return draw(m::neg_binomial_2_log_rng(a.view, b.view, g));
      }
      case ScalarRng::BetaProportion: {
        const auto a = r1(0), b = r1(1);
        return draw(m::beta_proportion_rng(a.view, b.view, g));
      }
      case ScalarRng::DiscreteRange: {
        const auto a = i1(0), b = i1(1);
        return draw(m::discrete_range_rng(a, b, g));
      }
      case ScalarRng::Frechet: {
        const auto a = r1(0), b = r1(1);
        return draw(m::frechet_rng(a.view, b.view, g));
      }
      case ScalarRng::Loglogistic: {
        const auto a = r1(0), b = r1(1);
        return draw(m::loglogistic_rng(a.view, b.view, g));
      }
      case ScalarRng::NegBinomial: {
        const auto a = r1(0), b = r1(1);
        return draw(m::neg_binomial_rng(a.view, b.view, g));
      }
      case ScalarRng::Pareto: {
        const auto a = r1(0), b = r1(1);
        return draw(m::pareto_rng(a.view, b.view, g));
      }
      case ScalarRng::ScaledInvChiSquare: {
        const auto a = r1(0), b = r1(1);
        return draw(m::scaled_inv_chi_square_rng(a.view, b.view, g));
      }
      case ScalarRng::VonMises: {
        const auto a = r1(0), b = r1(1);
        return draw(m::von_mises_rng(a.view, b.view, g));
      }
      case ScalarRng::BetaBinomial: {
        // When both shape parameters are scalar, Stan Math draws a single
        // shared beta variate for all elements of N.
        if (args[1].scalar && args[2].scalar) {
          if (bc.all_empty) {
            if (output_size != 0)
              throw std::logic_error("RNG output size mismatch");
            return;
          }
          const auto n_vec = i1(0);
          m::check_nonnegative("beta_binomial_rng", "Population size parameter",
                               n_vec);
          const double alpha = args[1].data[0], beta = args[2].data[0];
          m::check_positive_finite("beta_binomial_rng",
                                   "First prior sample size parameter", alpha);
          m::check_positive_finite("beta_binomial_rng",
                                   "Second prior sample size parameter", beta);
          const RealMap a_map(&alpha, 1), b_map(&beta, 1);
          const double p = m::beta_rng(a_map, b_map, g)[0];
          const std::vector<double> p_buf(n_vec.size(), p);
          return draw(m::binomial_rng(
              n_vec,
              RealMap(p_buf.data(), static_cast<Eigen::Index>(n_vec.size())),
              g));
        }
        const RngBroadcast ab_bc = compute_rng_broadcast(args + 1, 2);
        const auto n_vec = i1(0);
        const auto a = rv(1, ab_bc.len), b = rv(2, ab_bc.len);
        return draw(m::beta_binomial_rng(n_vec, a.view, b.view, g));
      }
      case ScalarRng::StudentT: {
        const auto a = r1(0), b = r1(1), c = r1(2);
        return draw(m::student_t_rng(a.view, b.view, c.view, g));
      }
      case ScalarRng::BetaNegBinomial: {
        // Match Stan Math's validation even when r is empty (no size_zero
        // early return upstream) and draw a single shared beta variate when
        // both shape parameters are scalar.
        if (args[1].scalar && args[2].scalar) {
          const auto r_vec = r1(0);
          const double alpha = args[1].data[0], beta = args[2].data[0];
          m::check_positive_finite("beta_neg_binomial_rng",
                                   "Number of successes parameter", r_vec.view);
          m::check_positive_finite("beta_neg_binomial_rng",
                                   "Prior success parameter", alpha);
          m::check_positive_finite("beta_neg_binomial_rng",
                                   "Prior failure parameter", beta);
          const RealMap a_map(&alpha, 1), b_map(&beta, 1);
          const double p = m::beta_rng(a_map, b_map, g)[0];
          const double odds = std::exp(std::log(p) - m::log1m(p));
          const std::vector<double> odds_buf(
              static_cast<size_t>(r_vec.view.size()), odds);
          return draw(m::neg_binomial_rng(
              r_vec.view,
              RealMap(odds_buf.data(),
                      static_cast<Eigen::Index>(odds_buf.size())),
              g));
        }
        const RngBroadcast ab_bc = compute_rng_broadcast(args + 1, 2);
        if (bc.all_empty) {
          if (args[0].scalar)
            m::check_positive_finite("beta_neg_binomial_rng",
                                     "Number of successes parameter",
                                     args[0].data[0]);
          if (args[1].scalar)
            m::check_positive_finite("beta_neg_binomial_rng",
                                     "Prior success parameter",
                                     args[1].data[0]);
          if (args[2].scalar)
            m::check_positive_finite("beta_neg_binomial_rng",
                                     "Prior failure parameter",
                                     args[2].data[0]);
        }
        const auto r_vec = r1(0);
        const auto a = rv(1, ab_bc.len), b = rv(2, ab_bc.len);
        return draw(m::beta_neg_binomial_rng(r_vec.view, a.view, b.view, g));
      }
      case ScalarRng::ExpModNormal: {
        // Upstream leaves size_zero commented out, so scalar domain checks
        // still run when non-scalar inputs are all empty.
        if (bc.all_empty && bc.has_scalar) {
          if (args[0].scalar)
            m::check_finite("exp_mod_normal_rng", "Location parameter",
                            args[0].data[0]);
          if (args[1].scalar)
            m::check_positive_finite("exp_mod_normal_rng", "Scale parameter",
                                     args[1].data[0]);
          if (args[2].scalar)
            m::check_positive_finite("exp_mod_normal_rng",
                                     "Inv_scale parameter", args[2].data[0]);
        }
        const auto a = r1(0), b = r1(1), c = r1(2);
        return draw(m::exp_mod_normal_rng(a.view, b.view, c.view, g));
      }
      case ScalarRng::ParetoType2: {
        const auto a = r1(0), b = r1(1), c = r1(2);
        return draw(m::pareto_type_2_rng(a.view, b.view, c.view, g));
      }
      case ScalarRng::SkewDoubleExponential: {
        const auto a = r1(0), b = r1(1), c = r1(2);
        return draw(m::skew_double_exponential_rng(a.view, b.view, c.view, g));
      }
      case ScalarRng::SkewNormal: {
        const auto a = r1(0), b = r1(1), c = r1(2);
        return draw(m::skew_normal_rng(a.view, b.view, c.view, g));
      }
    }
  } catch (const std::domain_error& e) {
    if (bc.has_scalar)
      rethrow_normalized_rng_error(e, family, args, nargs, bc.all_scalar);
    throw;
  }
  throw std::logic_error("unknown scalar RNG family");
}

double scalar_rng_draw(ScalarRng family, const double* args, size_t nargs,
                       WaRng& rng) {
  if (nargs != scalar_rng_arity(family) || (nargs != 0 && args == nullptr))
    throw std::logic_error("malformed scalar RNG arguments");
  RngArgument container_args[3]{};
  for (size_t k = 0; k < nargs; ++k) container_args[k] = {args + k, 1, true};
  double result = 0.0;
  container_rng_draw(family, container_args, nargs, &result, 1, rng);
  return result;
}

int vector_integer_rng_draw(const double* probabilities, size_t size,
                            WaRng& rng, uint8_t variant) {
  if (size != 0 && probabilities == nullptr)
    throw std::logic_error("malformed categorical RNG arguments");
  Eigen::VectorXd theta(static_cast<Eigen::Index>(size));
  for (size_t i = 0; i < size; ++i)
    theta[static_cast<Eigen::Index>(i)] = probabilities[i];
  switch (variant) {
    case kCategoricalRngVariant:
      return stan::math::categorical_rng(theta, rng.gen());
    case kCategoricalLogitRngVariant:
      // Upstream indexes its cumulative sum even for an empty input. Reject
      // that invalid distribution before it consumes the stream or reads OOB.
      stan::math::check_nonzero_size("categorical_logit_rng",
                                     "Log odds parameter", theta);
      return stan::math::categorical_logit_rng(theta, rng.gen());
    case kPoissonBinomialRngVariant:
      return stan::math::poisson_binomial_rng(theta, rng.gen());
    default:
      throw std::logic_error("unknown vector-to-integer RNG family");
  }
}

void multi_normal_rng_draw(const double* location, size_t location_size,
                           const double* covariance, size_t covariance_size,
                           size_t covariance_rows, size_t covariance_cols,
                           double* output, size_t output_size, WaRng& rng,
                           bool cholesky) {
  if ((location_size != 0 && location == nullptr) ||
      (covariance_size != 0 && covariance == nullptr) ||
      (output_size != 0 && output == nullptr) || output_size != location_size ||
      (covariance_rows != 0 &&
       covariance_cols >
           std::numeric_limits<size_t>::max() / covariance_rows) ||
      covariance_rows * covariance_cols != covariance_size)
    throw std::logic_error("malformed multi-normal RNG arguments");
  // Stan Math does not check that the location has one element per row of
  // the covariance. A mismatch makes it write past the end of a buffer.
  if (covariance_rows == covariance_cols)
    stan::math::check_size_match(
        cholesky ? "multi_normal_cholesky_rng" : "multi_normal_rng",
        "Size of location parameter", location_size,
        "rows of covariance parameter", covariance_rows);

  Eigen::VectorXd mu(static_cast<Eigen::Index>(location_size));
  for (size_t i = 0; i < location_size; ++i)
    mu[static_cast<Eigen::Index>(i)] = location[i];
  Eigen::MatrixXd sigma(static_cast<Eigen::Index>(covariance_rows),
                        static_cast<Eigen::Index>(covariance_cols));
  for (size_t j = 0; j < covariance_cols; ++j)
    for (size_t i = 0; i < covariance_rows; ++i)
      sigma(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
          covariance[j * covariance_rows + i];

  const Eigen::VectorXd draw =
      cholesky ? stan::math::multi_normal_cholesky_rng(mu, sigma, rng.gen())
               : stan::math::multi_normal_rng(mu, sigma, rng.gen());
  for (size_t i = 0; i < output_size; ++i)
    output[i] = draw[static_cast<Eigen::Index>(i)];
}

void dirichlet_rng_draw(const double* alpha, size_t alpha_size, double* output,
                        size_t output_size, WaRng& rng) {
  if ((alpha_size != 0 && alpha == nullptr) ||
      (output_size != 0 && output == nullptr) || output_size != alpha_size)
    throw std::logic_error("malformed dirichlet RNG arguments");
  Eigen::VectorXd a(static_cast<Eigen::Index>(alpha_size));
  for (size_t i = 0; i < alpha_size; ++i)
    a[static_cast<Eigen::Index>(i)] = alpha[i];
  // Stan Math reads the first element of an empty vector.
  stan::math::check_nonzero_size("dirichlet_rng", "prior sample sizes", a);
  const Eigen::VectorXd draw = stan::math::dirichlet_rng(a, rng.gen());
  for (size_t i = 0; i < output_size; ++i)
    output[i] = draw[static_cast<Eigen::Index>(i)];
}

namespace {
constexpr auto kReal = RngArgumentKind::Real;
constexpr auto kInt = RngArgumentKind::Int;
constexpr auto kVector = RngArgumentKind::Vector;
constexpr auto kMatrix = RngArgumentKind::Matrix;

constexpr LibraryRngSpec kLibraryRngs[] = {
    {LibraryRng::Multinomial,
     "multinomial_rng",
     2,
     {kVector, kInt},
     RngResultKind::IntArray},
    {LibraryRng::MultinomialLogit,
     "multinomial_logit_rng",
     2,
     {kVector, kInt},
     RngResultKind::IntArray},
    {LibraryRng::DirichletMultinomial,
     "dirichlet_multinomial_rng",
     2,
     {kVector, kInt},
     RngResultKind::IntArray},
    {LibraryRng::HmmLatent,
     "hmm_latent_rng",
     3,
     {kMatrix, kMatrix, kVector},
     RngResultKind::IntArray},
    {LibraryRng::MultiStudentT,
     "multi_student_t_rng",
     3,
     {kReal, kVector, kMatrix},
     RngResultKind::Vector},
    {LibraryRng::MultiStudentTCholesky,
     "multi_student_t_cholesky_rng",
     3,
     {kReal, kVector, kMatrix},
     RngResultKind::Vector},
    {LibraryRng::OrderedLogistic,
     "ordered_logistic_rng",
     2,
     {kReal, kVector},
     RngResultKind::Int},
    {LibraryRng::OrderedProbit,
     "ordered_probit_rng",
     2,
     {kReal, kVector},
     RngResultKind::Int},
    {LibraryRng::Hypergeometric,
     "hypergeometric_rng",
     3,
     {kInt, kInt, kInt},
     RngResultKind::Int},
    {LibraryRng::LkjCorr,
     "lkj_corr_rng",
     2,
     {kInt, kReal},
     RngResultKind::Matrix},
    {LibraryRng::LkjCorrCholesky,
     "lkj_corr_cholesky_rng",
     2,
     {kInt, kReal},
     RngResultKind::Matrix},
    {LibraryRng::Wishart,
     "wishart_rng",
     2,
     {kReal, kMatrix},
     RngResultKind::Matrix},
    {LibraryRng::WishartCholesky,
     "wishart_cholesky_rng",
     2,
     {kReal, kMatrix},
     RngResultKind::Matrix},
    {LibraryRng::InvWishart,
     "inv_wishart_rng",
     2,
     {kReal, kMatrix},
     RngResultKind::Matrix},
    {LibraryRng::InvWishartCholesky,
     "inv_wishart_cholesky_rng",
     2,
     {kReal, kMatrix},
     RngResultKind::Matrix},
    {LibraryRng::BernoulliLogitGlm,
     "bernoulli_logit_glm_rng",
     3,
     {kMatrix, kVector, kVector},
     RngResultKind::IntArray},
    {LibraryRng::BernoulliLogitGlmScalar,
     "bernoulli_logit_glm_rng",
     3,
     {kMatrix, kReal, kVector},
     RngResultKind::IntArray},
    {LibraryRng::MultiNormalPrec,
     "multi_normal_prec_rng",
     2,
     {kVector, kMatrix},
     RngResultKind::Vector},
    {LibraryRng::MatrixNormalPrec,
     "matrix_normal_prec_rng",
     3,
     {kMatrix, kMatrix, kMatrix},
     RngResultKind::Matrix},
};

Eigen::VectorXd rng_vector(const RngArgument& arg) {
  return Eigen::Map<const Eigen::VectorXd>(arg.data, arg.size);
}
Eigen::MatrixXd rng_matrix(const RngArgument& arg) {
  if (arg.rows * arg.cols != arg.size)
    throw std::logic_error("malformed library RNG matrix argument");
  return Eigen::Map<const Eigen::MatrixXd>(arg.data, arg.rows, arg.cols);
}
int rng_int(const RngArgument& arg) { return static_cast<int>(arg.data[0]); }
// An array of `rows` locations, each of `cols` values, stored one after
// another.
std::vector<Eigen::VectorXd> rng_locations(const RngArgument& arg) {
  if (arg.rows * arg.cols != arg.size)
    throw std::logic_error("malformed library RNG location array");
  std::vector<Eigen::VectorXd> out;
  out.reserve(arg.rows);
  for (size_t k = 0; k < arg.rows; ++k)
    out.emplace_back(Eigen::Map<const Eigen::VectorXd>(
        arg.data + k * arg.cols, static_cast<Eigen::Index>(arg.cols)));
  return out;
}

RngDraw rng_result(int value) { return {{static_cast<double>(value)}, 1, 1}; }
RngDraw rng_result(const std::vector<int>& values) {
  return {std::vector<double>(values.begin(), values.end()),
          static_cast<int64_t>(values.size()), 1};
}
RngDraw rng_result(const Eigen::MatrixXd& values) {
  return {std::vector<double>(values.data(), values.data() + values.size()),
          values.rows(), values.cols()};
}
// One draw per location, one after another.
RngDraw rng_result(const std::vector<Eigen::VectorXd>& draws) {
  RngDraw out;
  for (const Eigen::VectorXd& d : draws)
    out.values.insert(out.values.end(), d.data(), d.data() + d.size());
  out.rows = draws.empty() ? 0 : draws[0].size();
  out.cols = static_cast<int64_t>(draws.size());
  return out;
}
}  // namespace

const LibraryRngSpec* library_rng_spec(const std::string& name) {
  for (const LibraryRngSpec& spec : kLibraryRngs)
    if (name == spec.name) return &spec;
  return nullptr;
}

const LibraryRngSpec* library_rng_spec(uint8_t variant) {
  for (const LibraryRngSpec& spec : kLibraryRngs)
    if (variant == static_cast<uint8_t>(spec.family)) return &spec;
  return nullptr;
}

RngDraw library_rng_draw(const LibraryRngSpec& spec, const RngArgument* args,
                         size_t nargs, WaRng& rng) {
  if (nargs != spec.arity || args == nullptr)
    throw std::logic_error("malformed library RNG arguments");
  for (size_t k = 0; k < nargs; ++k)
    if (args[k].size != 0 && args[k].data == nullptr)
      throw std::logic_error("malformed library RNG argument");
  auto& g = rng.gen();
  namespace m = stan::math;
  const RngArgument* a = args;
  switch (spec.family) {
    case LibraryRng::Multinomial:
      return rng_result(m::multinomial_rng(rng_vector(a[0]), rng_int(a[1]), g));
    case LibraryRng::MultinomialLogit:
      return rng_result(
          m::multinomial_logit_rng(rng_vector(a[0]), rng_int(a[1]), g));
    case LibraryRng::DirichletMultinomial:
      return rng_result(
          m::dirichlet_multinomial_rng(rng_vector(a[0]), rng_int(a[1]), g));
    case LibraryRng::HmmLatent: {
      // Stan Math reads the first column of log_omegas, which may be empty.
      // Its own checks come first, so they keep their messages.
      // Local copy of stan::math::hmm_latent_rng: the upstream header includes
      // <boost/random.hpp> solely for boost::random::discrete_distribution.
      const Eigen::MatrixXd log_omegas = rng_matrix(a[0]);
      const Eigen::MatrixXd Gamma = rng_matrix(a[1]);
      const Eigen::VectorXd rho = rng_vector(a[2]);
      m::hmm_check(log_omegas, Gamma, rho, "hmm_latent_rng");
      m::check_nonzero_size("hmm_latent_rng", "log_omegas", log_omegas);
      const int n_states = static_cast<int>(log_omegas.rows());
      const int n_transitions = static_cast<int>(log_omegas.cols()) - 1;
      const Eigen::MatrixXd omegas = log_omegas.array().exp();
      Eigen::MatrixXd alphas(n_states, n_transitions + 1);
      alphas.col(0) = omegas.col(0).cwiseProduct(rho);
      alphas.col(0) /= alphas.col(0).maxCoeff();
      for (int n = 0; n < n_transitions; ++n) {
        alphas.col(n + 1) =
            omegas.col(n + 1).cwiseProduct(Gamma.transpose() * alphas.col(n));
        alphas.col(n + 1) /= alphas.col(n + 1).maxCoeff();
      }
      Eigen::VectorXd beta = Eigen::VectorXd::Ones(n_states);
      std::vector<int> hidden_states(static_cast<size_t>(n_transitions) + 1);
      std::vector<double> probs(static_cast<size_t>(n_states));
      Eigen::Map<Eigen::VectorXd> probs_vec(probs.data(), n_states);
      probs_vec = alphas.col(n_transitions) / alphas.col(n_transitions).sum();
      boost::random::discrete_distribution<> cat_last(probs);
      hidden_states[n_transitions] = cat_last(g) + stan::error_index::value;
      for (int n = n_transitions; n-- > 0;) {
        const int last_hs = hidden_states[n + 1] - stan::error_index::value;
        probs_vec = alphas.col(n).cwiseProduct(Gamma.col(last_hs)) *
                    beta(last_hs) * omegas(last_hs, n + 1);
        probs_vec /= probs_vec.sum();
        boost::random::discrete_distribution<> cat_hidden(probs);
        hidden_states[n] = cat_hidden(g) + stan::error_index::value;
        beta = Gamma * (omegas.col(n + 1).cwiseProduct(beta));
        beta /= beta.maxCoeff();
      }
      return rng_result(hidden_states);
    }
    case LibraryRng::MultiStudentT:
      if (a[1].rows != 0)
        return rng_result(m::multi_student_t_rng(
            a[0].data[0], rng_locations(a[1]), rng_matrix(a[2]), g));
      return rng_result(m::multi_student_t_rng(a[0].data[0], rng_vector(a[1]),
                                               rng_matrix(a[2]), g));
    case LibraryRng::MultiStudentTCholesky:
      if (a[1].rows != 0)
        return rng_result(m::multi_student_t_cholesky_rng(
            a[0].data[0], rng_locations(a[1]), rng_matrix(a[2]), g));
      return rng_result(m::multi_student_t_cholesky_rng(
          a[0].data[0], rng_vector(a[1]), rng_matrix(a[2]), g));
    case LibraryRng::OrderedLogistic:
      return rng_result(
          m::ordered_logistic_rng(a[0].data[0], rng_vector(a[1]), g));
    case LibraryRng::OrderedProbit:
      return rng_result(
          m::ordered_probit_rng(a[0].data[0], rng_vector(a[1]), g));
    case LibraryRng::Hypergeometric:
      return rng_result(m::hypergeometric_rng(rng_int(a[0]), rng_int(a[1]),
                                              rng_int(a[2]), g));
    // Stan Math takes the dimension as size_t and loops K - 1 times, so a
    // dimension below 1 never finishes.
    case LibraryRng::LkjCorr:
      m::check_positive(spec.name, "Dimension", rng_int(a[0]));
      return rng_result(m::lkj_corr_rng(rng_int(a[0]), a[1].data[0], g));
    case LibraryRng::LkjCorrCholesky:
      m::check_positive(spec.name, "Dimension", rng_int(a[0]));
      return rng_result(
          m::lkj_corr_cholesky_rng(rng_int(a[0]), a[1].data[0], g));
    case LibraryRng::Wishart:
      return rng_result(m::wishart_rng(a[0].data[0], rng_matrix(a[1]), g));
    case LibraryRng::WishartCholesky:
      return rng_result(
          m::wishart_cholesky_rng(a[0].data[0], rng_matrix(a[1]), g));
    case LibraryRng::InvWishart:
      return rng_result(m::inv_wishart_rng(a[0].data[0], rng_matrix(a[1]), g));
    case LibraryRng::InvWishartCholesky:
      return rng_result(
          m::inv_wishart_cholesky_rng(a[0].data[0], rng_matrix(a[1]), g));
    case LibraryRng::BernoulliLogitGlm:
      return rng_result(m::bernoulli_logit_glm_rng(
          rng_matrix(a[0]), rng_vector(a[1]), rng_vector(a[2]), g));
    case LibraryRng::BernoulliLogitGlmScalar: {
      const Eigen::MatrixXd x = rng_matrix(a[0]);
      const double alpha = a[1].data[0];
      const Eigen::VectorXd beta = rng_vector(a[2]);
      // Stan Math's VectorBuilder<true, int, double>::type collapses to int
      // instead of std::vector<int>, so expand the scalar intercept to a
      // length-M vector before calling upstream (and check finiteness even
      // when M == 0). Pinned upstream stanc3 currently exposes only the
      // vector-intercept signature from Stan source.
      const Eigen::VectorXd alpha_vec =
          Eigen::VectorXd::Constant(x.rows(), alpha);
      const std::vector<int> draw =
          m::bernoulli_logit_glm_rng(x, alpha_vec, beta, g);
      if (x.rows() == 0)
        m::check_finite("bernoulli_logit_glm_rng", "Intercept", alpha);
      return rng_result(draw);
    }
    case LibraryRng::MultiNormalPrec:
      if (a[0].rows != 0)
        return rng_result(
            m::multi_normal_prec_rng(rng_locations(a[0]), rng_matrix(a[1]), g));
      return rng_result(
          m::multi_normal_prec_rng(rng_vector(a[0]), rng_matrix(a[1]), g));
    case LibraryRng::MatrixNormalPrec: {
      // Avoid pulling in RowMajor * Transpose<ColMajor> generic_product_impl
      // from stan::math::matrix_normal_prec_rng by applying LDLT solves and
      // permutations directly with identical checks, LDLT, and RNG draw order.
      static constexpr const char* kFn = "matrix_normal_prec_rng";
      const Eigen::MatrixXd Mu = rng_matrix(a[0]);
      const Eigen::MatrixXd Sigma = rng_matrix(a[1]);
      const Eigen::MatrixXd D = rng_matrix(a[2]);
      m::check_positive(kFn, "Sigma rows", Sigma.rows());
      m::check_finite(kFn, "Sigma", Sigma);
      m::check_symmetric(kFn, "Sigma", Sigma);
      m::check_positive(kFn, "D rows", D.rows());
      m::check_finite(kFn, "D", D);
      m::check_symmetric(kFn, "D", D);
      m::check_size_match(kFn, "Rows of location parameter", Mu.rows(),
                          "Rows of Sigma", Sigma.rows());
      m::check_size_match(kFn, "Columns of location parameter", Mu.cols(),
                          "Rows of D", D.rows());
      m::check_finite(kFn, "Location parameter", Mu);
      Eigen::LDLT<Eigen::MatrixXd> Sigma_ldlt(Sigma);
      Eigen::LDLT<Eigen::MatrixXd> D_ldlt(D);
      m::check_pos_semidefinite(kFn, "Sigma", Sigma_ldlt);
      m::check_pos_semidefinite(kFn, "D", D_ldlt);
      const int rows = static_cast<int>(Sigma.rows());
      const int cols = static_cast<int>(D.rows());
      boost::variate_generator<decltype(g)&, boost::normal_distribution<>>
          std_normal_rng(g, boost::normal_distribution<>(0, 1));
      Eigen::MatrixXd X(rows, cols);
      const Eigen::VectorXd row_stddev =
          Sigma_ldlt.vectorD().array().inverse().sqrt().matrix();
      const Eigen::VectorXd col_stddev =
          D_ldlt.vectorD().array().inverse().sqrt().matrix();
      for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) {
          X(r, c) = (row_stddev(r) * col_stddev(c)) * std_normal_rng();
        }
      }
      Sigma_ldlt.matrixU().solveInPlace(X);
      Eigen::MatrixXd Xt = X.transpose();
      D_ldlt.matrixU().solveInPlace(Xt);
      Eigen::MatrixXd Y = Xt.transpose();
      Y = Sigma_ldlt.transpositionsP().transpose() * Y;
      Y = Y * D_ldlt.transpositionsP();
      Y += Mu;
      return rng_result(Y);
    }
  }
  throw std::logic_error("unknown library RNG family");
}

}  // namespace stanli
