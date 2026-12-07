// The generated-quantities RNG stream and draw helpers.
//
// WaRng is the stream a caller owns while drawing: one per chain or thread,
// never one per model. The draw helpers below are the one implementation of
// each RNG family that the OP_RNG kernel, write_array's StanLIR programs and
// the transformed-data interpreter (interpreted_rng_call) all call, so every
// path invokes the exact same Stan Math function with the exact same stream.
#ifndef STANLI_RNG_DRAW_HPP
#define STANLI_RNG_DRAW_HPP

#include <stanli/data.hpp>
#include <stanli/mir.hpp>
#include <stanli/rng_family.hpp>

#include <stan/services/util/create_rng.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace stanli {

template <typename T>
class MirInterp;

// The generated-quantities RNG stream. The CALLER owns it, because a
// stream belongs to whoever is drawing rather than to the model: two
// chains sharing one model must not share one stream, and a model-owned
// member cannot express that. It is not thread-safe -- one per drawing
// thread, which is also what BridgeStan's bs_rng asks of its callers.
class WaRng {
 public:
  explicit WaRng(unsigned seed, unsigned chain = 0)
      : gen_(stan::services::util::create_rng(seed, chain)) {}
  void seed(unsigned s, unsigned chain = 0) {
    gen_ = stan::services::util::create_rng(s, chain);
  }
  stan::rng_t& gen() { return gen_; }

 private:
  stan::rng_t gen_;
};

// The draw helpers for the families rng_family.hpp classifies. One helper
// per family, shared by OP_RNG and the transformed-data interpreter, so both
// paths invoke the exact same Stan Math function with the exact same stream.
double scalar_rng_draw(ScalarRng family, const double* args, size_t nargs,
                       WaRng& rng);
// Preserve language scalar/container identity even for zero/one elements.
// Vectorized calls validate complete arguments before consuming the stream.
struct RngArgument {
  const double* data;
  size_t size;
  bool scalar;
  // The shape of a matrix argument to a library RNG.
  size_t rows = 0;
  size_t cols = 0;
};
void container_rng_draw(ScalarRng family, const RngArgument* args, size_t nargs,
                        double* output, size_t output_size, WaRng& rng);
int vector_integer_rng_draw(const double* probabilities, size_t size,
                            WaRng& rng,
                            uint8_t variant = kCategoricalRngVariant);
void multi_normal_rng_draw(const double* location, size_t location_size,
                           const double* covariance, size_t covariance_size,
                           size_t covariance_rows, size_t covariance_cols,
                           double* output, size_t output_size, WaRng& rng,
                           bool cholesky = false);
void dirichlet_rng_draw(const double* alpha, size_t alpha_size, double* output,
                        size_t output_size, WaRng& rng);
// One library RNG draw, column-major, with the shape Stan Math returned.
struct RngDraw {
  std::vector<double> values;
  int64_t rows = 0;
  int64_t cols = 0;
};
RngDraw library_rng_draw(const LibraryRngSpec& spec, const RngArgument* args,
                         size_t nargs, WaRng& rng);

// The interpreter's RNG vocabulary: every `_rng` spelling transformed data
// can draw, evaluated with `in` and advancing `rng`. Returns false for a name
// outside the vocabulary; the caller then falls through to its remaining hooks
// and finally to "unsupported".
bool interpreted_rng_call(MirInterp<double>& in, const mir::Expr& e,
                          DataMap::Entry* out, WaRng& rng);

}  // namespace stanli

#endif
