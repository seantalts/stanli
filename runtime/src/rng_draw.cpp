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
// Only this boundary chooses C++ scalar/container overloads. All validation
// and generation remain in Stan Math, including empty-input behavior and
// validation before the first draw. Numeric graph storage stays unchanged.
template <bool Integer = false, class F>
void with_rng_argument(const RngArgument& arg, F&& f) {
  if (arg.scalar) {
    if constexpr (Integer)
      f(static_cast<int>(arg.data[0]));
    else
      f(arg.data[0]);
  } else if constexpr (Integer) {
    std::vector<int> values(arg.size);
    for (size_t i = 0; i < arg.size; ++i)
      values[i] = static_cast<int>(arg.data[i]);
    f(values);
  } else {
    f(Eigen::Map<const Eigen::VectorXd>(arg.data, arg.size));
  }
}

// Calls `call` with the first N arguments, each in its scalar or container
// form. Bit k of IntArguments makes argument k a Stan int.
template <size_t N, unsigned IntArguments = 0, size_t K = 0, class F,
          class... Bound>
void with_rng_arguments(const RngArgument* args, F&& call,
                        const Bound&... bound) {
  if constexpr (K == N) {
    call(bound...);
  } else {
    with_rng_argument<((IntArguments >> K) & 1u) != 0>(
        args[K], [&](const auto& a) {
          with_rng_arguments<N, IntArguments, K + 1>(args, call, bound..., a);
        });
  }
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
  namespace m = stan::math;
  switch (family) {
    case ScalarRng::StdNormal:
      return draw(m::std_normal_rng(g));
    case ScalarRng::ChiSquare:
      return with_rng_arguments<1>(
          args, [&](const auto&... a) { draw(m::chi_square_rng(a..., g)); });
    case ScalarRng::PoissonLog:
      return with_rng_arguments<1>(
          args, [&](const auto&... a) { draw(m::poisson_log_rng(a..., g)); });
    case ScalarRng::Bernoulli:
      return with_rng_arguments<1>(
          args, [&](const auto&... a) { draw(m::bernoulli_rng(a..., g)); });
    case ScalarRng::Exponential:
      return with_rng_arguments<1>(
          args, [&](const auto&... a) { draw(m::exponential_rng(a..., g)); });
    case ScalarRng::Poisson:
      return with_rng_arguments<1>(
          args, [&](const auto&... a) { draw(m::poisson_rng(a..., g)); });
    case ScalarRng::BernoulliLogit:
      return with_rng_arguments<1>(args, [&](const auto&... a) {
        draw(m::bernoulli_logit_rng(a..., g));
      });
    case ScalarRng::YuleSimon:
      return with_rng_arguments<1>(
          args, [&](const auto&... a) { draw(m::yule_simon_rng(a..., g)); });
    case ScalarRng::InvChiSquare:
      return with_rng_arguments<1>(args, [&](const auto&... a) {
        draw(m::inv_chi_square_rng(a..., g));
      });
    case ScalarRng::Rayleigh:
      return with_rng_arguments<1>(
          args, [&](const auto&... a) { draw(m::rayleigh_rng(a..., g)); });
    case ScalarRng::Uniform:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::uniform_rng(a..., g)); });
    case ScalarRng::Normal:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::normal_rng(a..., g)); });
    case ScalarRng::Lognormal:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::lognormal_rng(a..., g)); });
    case ScalarRng::Binomial:
      return with_rng_arguments<2, 1>(
          args, [&](const auto&... a) { draw(m::binomial_rng(a..., g)); });
    case ScalarRng::Gumbel:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::gumbel_rng(a..., g)); });
    case ScalarRng::Gamma:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::gamma_rng(a..., g)); });
    case ScalarRng::InvGamma:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::inv_gamma_rng(a..., g)); });
    case ScalarRng::Beta:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::beta_rng(a..., g)); });
    case ScalarRng::Cauchy:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::cauchy_rng(a..., g)); });
    case ScalarRng::DoubleExponential:
      return with_rng_arguments<2>(args, [&](const auto&... a) {
        draw(m::double_exponential_rng(a..., g));
      });
    case ScalarRng::Logistic:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::logistic_rng(a..., g)); });
    case ScalarRng::Weibull:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::weibull_rng(a..., g)); });
    case ScalarRng::NegBinomial2:
      return with_rng_arguments<2>(args, [&](const auto&... a) {
        draw(m::neg_binomial_2_rng(a..., g));
      });
    case ScalarRng::NegBinomial2Log:
      return with_rng_arguments<2>(args, [&](const auto&... a) {
        draw(m::neg_binomial_2_log_rng(a..., g));
      });
    case ScalarRng::BetaProportion:
      return with_rng_arguments<2>(args, [&](const auto&... a) {
        draw(m::beta_proportion_rng(a..., g));
      });
    case ScalarRng::DiscreteRange:
      return with_rng_arguments<2, 3>(args, [&](const auto&... a) {
        draw(m::discrete_range_rng(a..., g));
      });
    case ScalarRng::Frechet:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::frechet_rng(a..., g)); });
    case ScalarRng::Loglogistic:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::loglogistic_rng(a..., g)); });
    case ScalarRng::NegBinomial:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::neg_binomial_rng(a..., g)); });
    case ScalarRng::Pareto:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::pareto_rng(a..., g)); });
    case ScalarRng::ScaledInvChiSquare:
      return with_rng_arguments<2>(args, [&](const auto&... a) {
        draw(m::scaled_inv_chi_square_rng(a..., g));
      });
    case ScalarRng::VonMises:
      return with_rng_arguments<2>(
          args, [&](const auto&... a) { draw(m::von_mises_rng(a..., g)); });
    case ScalarRng::BetaBinomial:
      return with_rng_arguments<3, 1>(
          args, [&](const auto&... a) { draw(m::beta_binomial_rng(a..., g)); });
    case ScalarRng::StudentT:
      return with_rng_arguments<3>(
          args, [&](const auto&... a) { draw(m::student_t_rng(a..., g)); });
    case ScalarRng::BetaNegBinomial:
      return with_rng_arguments<3>(args, [&](const auto&... a) {
        draw(m::beta_neg_binomial_rng(a..., g));
      });
    case ScalarRng::ExpModNormal:
      return with_rng_arguments<3>(args, [&](const auto&... a) {
        draw(m::exp_mod_normal_rng(a..., g));
      });
    case ScalarRng::ParetoType2:
      return with_rng_arguments<3>(
          args, [&](const auto&... a) { draw(m::pareto_type_2_rng(a..., g)); });
    case ScalarRng::SkewDoubleExponential:
      return with_rng_arguments<3>(args, [&](const auto&... a) {
        draw(m::skew_double_exponential_rng(a..., g));
      });
    case ScalarRng::SkewNormal:
      return with_rng_arguments<3>(
          args, [&](const auto&... a) { draw(m::skew_normal_rng(a..., g)); });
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
