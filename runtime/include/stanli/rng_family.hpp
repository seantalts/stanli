// The generated-quantities RNG vocabulary, shared by everything that has to
// agree on it: the graph lowering, the StanLIR region lowerer, the OP_RNG
// kernel, and the transformed-data interpreter. One enum and one set of
// classifiers, so no two of them can disagree about which Stan function a
// draw is, how many arguments it takes, or whether its result is an integer.
//
// The draw helpers themselves live in rng_draw.hpp, because they need the
// caller-owned stream; a compiler only needs to classify, so it can include
// this and nothing else.
#ifndef STANLI_RNG_FAMILY_HPP
#define STANLI_RNG_FAMILY_HPP

#include <cstddef>
#include <cstdint>
#include <string>

namespace stanli {

// The scalar-argument graph-native RNG tranche.
enum class ScalarRng : uint8_t {
  PoissonLog,
  Uniform,
  Bernoulli,
  Normal,
  Lognormal,
  Binomial,
  Gumbel,
  BetaBinomial,
  Exponential,
  // Preserve the existing container-variant numbers (9 through 11).
  Poisson = 12,
  StudentT,
  BernoulliLogit,
  StdNormal,
  Gamma,
  InvGamma,
  Beta,
  ChiSquare,
  Cauchy,
  DoubleExponential,
  Logistic,
  Weibull,
  NegBinomial2,
  NegBinomial2Log,
  // Container variants below also reserve 26 through 28. Future scalar
  // additions must start at 29 to preserve the existing variant numbers.
  YuleSimon = 29,
  BetaNegBinomial,
  BetaProportion,
  DiscreteRange,
  ExpModNormal,
  Frechet,
  InvChiSquare,
  Loglogistic,
  NegBinomial,
  Pareto,
  ParetoType2,
  Rayleigh,
  ScaledInvChiSquare,
  SkewDoubleExponential,
  SkewNormal,
  VonMises,
};

// OP_RNG's first non-scalar-argument variant. Keep it outside ScalarRng:
// scalar_rng_draw's `nargs` counts scalar doubles, whereas categorical has
// one logical argument containing an arbitrary number of probabilities.
inline constexpr uint8_t kCategoricalRngVariant =
    static_cast<uint8_t>(ScalarRng::Exponential) + 1;
inline constexpr uint8_t kMultiNormalRngVariant = kCategoricalRngVariant + 1;
inline constexpr uint8_t kDirichletRngVariant = kMultiNormalRngVariant + 1;

// Append new container families without changing existing opcode variants.
inline constexpr uint8_t kCategoricalLogitRngVariant = 26;
inline constexpr uint8_t kPoissonBinomialRngVariant =
    kCategoricalLogitRngVariant + 1;
inline constexpr uint8_t kMultiNormalCholeskyRngVariant =
    kPoissonBinomialRngVariant + 1;

// The Stan spelling of each family, so the graph lowering and the register
// program's region compiler recognize exactly the same set. Null for a name
// outside the tranche.
const ScalarRng* scalar_rng_family(const std::string& name);
size_t scalar_rng_arity(ScalarRng family);
bool scalar_rng_is_int(ScalarRng family);
// Bit k is set when argument k is a Stan int (a count or a range bound).
unsigned scalar_rng_int_arguments(ScalarRng family);

// Stan Math RNGs that take vector or matrix arguments or return a container,
// each called with one Stan signature's arguments. OP_RNG's variant is the
// family's value, above every ScalarRng and container variant.
enum class LibraryRng : uint8_t {
  Multinomial = 64,
  MultinomialLogit,
  DirichletMultinomial,
  HmmLatent,
  MultiStudentT,
  MultiStudentTCholesky,
  OrderedLogistic,
  OrderedProbit,
  Hypergeometric,
  LkjCorr,
  LkjCorrCholesky,
  Wishart,
  WishartCholesky,
  InvWishart,
  InvWishartCholesky,
  BernoulliLogitGlm,
  BernoulliLogitGlmScalar,
  MultiNormalPrec,
  MatrixNormalPrec,
};
static_assert(static_cast<uint8_t>(ScalarRng::VonMises) <
                  static_cast<uint8_t>(LibraryRng::Multinomial),
              "library RNG variants must not overlap the scalar families");

// A library RNG argument is a real or int scalar, a vector (or row vector),
// or a matrix (a row vector counts as one row).
enum class RngArgumentKind : uint8_t { Real, Int, Vector, Matrix };
enum class RngResultKind : uint8_t { Int, IntArray, Vector, Matrix };

struct LibraryRngSpec {
  LibraryRng family;
  const char* name;
  uint8_t arity;
  RngArgumentKind args[3];
  RngResultKind result;
};

// The spec for a Stan name or an OP_RNG variant, or null.
const LibraryRngSpec* library_rng_spec(const std::string& name);
const LibraryRngSpec* library_rng_spec(uint8_t variant);

}  // namespace stanli

#endif
