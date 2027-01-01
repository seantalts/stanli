// Resolvers for probability functions over the one function table in
// function_registry.cpp. StanLIR lowering and MIR interpretation use these
// same descriptors; they differ only in how they materialize an argument.
#ifndef STANLI_DENSITY_REGISTRY_HPP
#define STANLI_DENSITY_REGISTRY_HPP

#include <stanli/density_layout.hpp>
#include <stanli/function_shape.hpp>
#include <stanli/kernel_types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stanli {

// The statistic a packed wiener op computes.
enum class WienerKind : int { Lpdf = 0, Lcdf = 1, Lccdf = 2 };

enum class DensityShape : uint8_t {
  Plain,
  // The integer outcome remains a runtime input rather than being copied to
  // idata.  This preserves data-only expressions and the scalar-vs-array
  // overload distinction while the vector argument stays one atomic value.
  Categorical,
  // Two or more vector/row_vector arguments, each of which may independently
  // be an array of vectors. The innermost vector width and array counts are
  // validated and encoded once for every backend.
  VectorizedVectors,
  LastMatrixRowsAndRepetitions,
};

// Most registered probability functions become graph-kernel calls.  A
// density whose complete signature is integer-valued has no differentiable
// edge to attach such a call to; evaluate it directly, but keep that choice
// in the same registry so every MIR backend gets the same support.
enum class DensityEvaluationPolicy : uint8_t {
  GraphKernel,
  AllInteger,
  Stdlib,
};

enum class AllIntegerDensity : uint8_t {
  None,
  HypergeometricLpmf,
  DiscreteRangeLpmf,
  DiscreteRangeCdf,
  DiscreteRangeLcdf,
  DiscreteRangeLccdf,
};

// OP_ALL_INTEGER_DENSITY's variant: which density, and propto.
struct AllIntegerMode {
  AllIntegerDensity density = AllIntegerDensity::None;
  bool propto = false;

  constexpr uint8_t byte() const {
    return (uint8_t)((uint8_t)density |
                     (propto ? DensityMode::kProptoBit : 0u));
  }
  static constexpr AllIntegerMode of(uint8_t byte) {
    return {(AllIntegerDensity)(byte & ~DensityMode::kProptoBit),
            (byte & DensityMode::kProptoBit) != 0};
  }
};

struct IntegerDensityArgument {
  std::vector<int> values;
  // A language scalar broadcasts.  A one-element array does not.
  bool scalar = false;
};

using DensityArgumentShape = FunctionArgumentShape;

// A size mismatch Stan Math reports when the density runs. The message is
// Stan's, without the leading "<function>: ".
struct DensitySizeError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

// The arguments that a density's Stan Math function passes to
// check_consistent_sizes, in that call's order, with the names it reports.
// Every container among them must have the size of the first container; a
// language scalar broadcasts, and a one-element container is still a
// container. A density whose Stan Math function makes no such call has no
// entry.
struct DensitySizeName {
  int argument;
  const char* name;
};
struct DensitySizeCheck {
  // Every density's check_consistent_sizes call passes at most 5 arguments;
  // fixed inline storage keeps the lookup table constexpr in .rodata with zero
  // heap allocations or static constructors.
  struct ArgList {
    DensitySizeName items[5] = {};
    uint8_t count = 0;
    constexpr ArgList() = default;
    constexpr ArgList(DensitySizeName a) : items{a}, count(1) {}
    constexpr ArgList(DensitySizeName a, DensitySizeName b)
        : items{a, b}, count(2) {}
    constexpr ArgList(DensitySizeName a, DensitySizeName b, DensitySizeName c)
        : items{a, b, c}, count(3) {}
    constexpr ArgList(DensitySizeName a, DensitySizeName b, DensitySizeName c,
                      DensitySizeName d)
        : items{a, b, c, d}, count(4) {}
    constexpr ArgList(DensitySizeName a, DensitySizeName b, DensitySizeName c,
                      DensitySizeName d, DensitySizeName e)
        : items{a, b, c, d, e}, count(5) {}
    constexpr const DensitySizeName* begin() const noexcept { return items; }
    constexpr const DensitySizeName* end() const noexcept {
      return items + count;
    }
    constexpr size_t size() const noexcept { return count; }
    constexpr bool empty() const noexcept { return count == 0; }
    constexpr const DensitySizeName& operator[](size_t i) const noexcept {
      return items[i];
    }
  };
  const char* function;
  ArgList arguments;
};
const DensitySizeCheck* density_size_check(std::string_view function);

struct VectorizedDensityLayout {
  int64_t width = 0;
  // One entry for every set bit in DensitySpec::vectorized_vector_args, in
  // source-argument order: the number of vectors, 1 for a language
  // vector/row_vector.
  std::vector<int> vector_counts;
  // Bit j: entry j is an array of vectors.
  int array_mask = 0;
};

struct DensityCallArgument {
  FunctionArgumentShape shape;
  std::vector<int> integers;
  bool scalar = false;
  bool data_only = true;
  bool active = false;
  // The length is set when the call runs; shape holds only its capacity.
  bool runtime_length = false;
};

// The shared descriptor for a leading integer argument: a language scalar or
// a rank-one integer array holding the materialized values.
DensityCallArgument integer_density_argument(std::vector<int> values,
                                             bool scalar, bool data_only);

struct DensityCallPlan {
  std::vector<int> idata;
  // Each idata position that holds an integer argument's value, and the
  // index of that value among all the integer arguments' values in order.
  // Filled for the plain and vectorized layouts; a GLM, poisson_binomial or
  // all-integer plan rebuilds idata and leaves it empty.
  std::vector<std::pair<int32_t, int32_t>> integer_slots;
  uint8_t variant = 0;
  uint8_t activity_mask = 0;
  bool empty_result = false;
};

struct DensitySpec {
  uint16_t opcode;
  int arity;
  int integer_args;
  bool glm_layout = false;
  DensityShape shape = DensityShape::Plain;
  int activity_mask = -1;  // negative: derive from MIR arguments
  // The single integer group is one outcome per vectorized lane. A scalar
  // outcome may therefore be expanded to the real arguments' lane count.
  bool lane_outcome = false;
  // Index among real arguments of a GLM's design matrix.
  uint8_t glm_matrix_arg = 0;
  DensityEvaluationPolicy evaluation = DensityEvaluationPolicy::GraphKernel;
  AllIntegerDensity all_integer = AllIntegerDensity::None;
  // Real-input mask (after integer arguments) for vector/row_vector arguments
  // which also accept an array of vectors.
  uint8_t vectorized_vector_args = 0;
  bool categorical_logit = false;
  const DensitySizeCheck* size_check = nullptr;
};

// OP_CATEGORICAL's ordinary variant byte replaces its former opaque per-op
// payload.  Bit zero deliberately denotes the only differentiable argument,
// regardless of its input position; the remaining bits describe the Stan
// overload selected by the source call.
inline constexpr uint8_t kCategoricalArgAutodiff = 1u << 0;
inline constexpr uint8_t kCategoricalLogit = 1u << 1;
inline constexpr uint8_t kCategoricalScalarOutcome = 1u << 2;
// With kCategoricalScalarOutcome: input 0 holds one outcome per row and
// input 1 the rows end to end, each row the scalar-outcome call. An output
// of one element is the rows' lps summed in order (pass_reroll_densities);
// an output of one element per row is each row's lp (vectorize_loops,
// whose TargetAdd then adds them as the loop did). Both set it when they
// batch trips (rows_site).
inline constexpr uint8_t kCategoricalRows = 1u << 3;
inline constexpr uint8_t kCategoricalPropto = DensityMode::kProptoBit;
std::vector<int> pack_all_integer_density_arguments(
    const std::vector<IntegerDensityArgument>& arguments);
// Dispatches each source argument as either an int or vector<int>, preserving
// Stan Math's vectorization, validation order, and propto support checks.
double evaluate_packed_all_integer_density(AllIntegerDensity density,
                                           const int* packed, int64_t size,
                                           bool propto);

// Validate and encode the common (vector-or-array-of-vectors, ..., square
// matrix) signature. This is shared by graph lowering, runtime-control
// lowering, and MIR interpretation; adding another density with this input
// contract requires registry metadata rather than backend-specific handling.
VectorizedDensityLayout vectorized_density_layout(
    const DensitySpec& spec,
    const std::vector<DensityArgumentShape>& arguments);

// Resolve every backend-independent part of a density invocation. Backends
// only adapt their local values into DensityCallArgument and materialize the
// resulting graph call (or its constant all-integer result).
DensityCallPlan density_call_plan(
    const DensitySpec& spec, const std::vector<DensityCallArgument>& arguments,
    bool propto);

struct Kernel;

// OP_RUNTIME_INT_DENSITY's payload: a density call whose integer arguments
// are values that the program computes as it runs (y[n] in a rolled loop,
// an RNG draw or an index in write_array), so they cannot be packed into
// idata when the call is lowered. The op's input 0 holds the integer
// arguments one after another; its other inputs are the real arguments in
// order.
//
// The call takes one of two forms:
// - Planned (kernel != nullptr; log_prob): the lowering planned the call
//   once, since only scalar integers vary. Each evaluation writes input 0's
//   values into `idata` at `slots` and runs `kernel` forward and backward
//   (runtime_int_density_bwd).
// - Unplanned (write_array): each evaluation plans the density with
//   density_call_plan on the integers that it reads, as the MIR
//   interpreter does for transformed data, and runs the kernel forward.
//   Integer arrays may change length. Forward only.
struct RuntimeIntDensity {
  const DensitySpec* spec = nullptr;
  std::string name;
  bool propto = false;
  // Parallel to the call's arguments. An integer argument reads `len`
  // values of input 0 from `offset`; a real argument keeps its plan.
  struct Argument {
    bool integer = false;
    bool scalar = false;
    bool data_only = false;
    int64_t offset = 0;
    int64_t len = 0;
    DensityCallArgument plan;
  };
  std::vector<Argument> arguments;
  // The planned form's kernel, variant, idata and integer slots
  // (DensityCallPlan::integer_slots: idata position, value of input 0).
  // A value of input 0 may fill any number of slots: one per element of a
  // vector argument that a scalar outcome broadcasts over, or none when
  // that vector is empty.
  const Kernel* kernel = nullptr;
  bool is_planned = false;
  uint8_t variant = 0;
  std::vector<int> idata;
  std::vector<std::pair<int32_t, int32_t>> slots;
  bool planned() const { return is_planned || kernel != nullptr; }
  uint16_t opcode() const { return spec ? spec->opcode : 0; }
};

// The planned form's backward. The forward of both forms is the registered
// OP_RUNTIME_INT_DENSITY kernel.
void runtime_int_density_bwd(KernelCtx& ctx);

}  // namespace stanli

#endif
