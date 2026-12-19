#include "expect.hpp"

#include <stanli/builtin_registry.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/function_registry.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/mir.hpp>
#include <stanli/optable.hpp>

#include <stan/math/prim.hpp>

#include <utility>
#include <vector>

#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>

// BuiltinSpec metadata, BuiltinLayout lanes, and size-mismatch messages.
static void check_builtin_layouts() {
  using namespace stanli;
  const auto shape =
      [](BuiltinArgumentKind value, BuiltinContainerKind container,
         std::vector<int64_t> dimensions, int64_t size,
         BuiltinContainerKind leaf = BuiltinContainerKind::Scalar) {
        return BuiltinArgumentShape{value, container, leaf,
                                    std::move(dimensions), size};
      };
  const BuiltinSpec* choose_spec = builtin_spec("choose", 2);
  if (choose_spec == nullptr || choose_spec->opcode != OP_CHOOSE ||
      choose_spec->arguments[0] != BuiltinArgumentKind::Integer ||
      choose_spec->arguments[1] != BuiltinArgumentKind::Integer ||
      choose_spec->result != FunctionArgumentKind::Integer ||
      choose_spec->activity_mask != 0) {
    ++failures;
    std::printf("FAIL choose BuiltinSpec metadata\n");
  }
  {
    const BuiltinSpec* atan2_spec = builtin_spec("atan2", 2);
    const BuiltinLayout layout = builtin_layout(
        *atan2_spec,
        {shape(BuiltinArgumentKind::Real, BuiltinContainerKind::Scalar, {}, 1),
         shape(BuiltinArgumentKind::Real, BuiltinContainerKind::Matrix, {2, 3},
               6)},
        "atan2", false);
    if (layout.lanes != 6 || layout.result_argument != 1) {
      ++failures;
      std::printf("FAIL scalar/matrix BuiltinLayout\n");
    }
    std::string rejected;
    try {
      (void)builtin_layout(*atan2_spec,
                           {shape(BuiltinArgumentKind::Real,
                                  BuiltinContainerKind::Vector, {3}, 3),
                            shape(BuiltinArgumentKind::Real,
                                  BuiltinContainerKind::Vector, {4}, 4)},
                           "atan2", false);
    } catch (const std::invalid_argument& error) {
      rejected = builtin_error_message("atan2", error);
    }
    if (rejected !=
        "Binary function: x (3, 1) and y (4, 1) must match in size") {
      ++failures;
      std::printf("FAIL logical-shape mismatch message: %s\n",
                  rejected.c_str());
    }
    rejected.clear();
    try {
      (void)builtin_layout(*builtin_spec("Plus__", 2),
                           {shape(BuiltinArgumentKind::Real,
                                  BuiltinContainerKind::RowVector, {3}, 3),
                            shape(BuiltinArgumentKind::Real,
                                  BuiltinContainerKind::RowVector, {4}, 4)},
                           "Plus__", false);
    } catch (const std::invalid_argument& error) {
      rejected = builtin_error_message("Plus__", error);
    }
    if (rejected != "add: m1 (1, 3) and m2 (1, 4) must match in size") {
      ++failures;
      std::printf("FAIL operator size mismatch message: %s\n",
                  rejected.c_str());
    }
    rejected.clear();
    try {
      (void)builtin_layout(*builtin_spec("Plus__", 2),
                           {shape(BuiltinArgumentKind::Real,
                                  BuiltinContainerKind::RowVector, {3}, 3),
                            shape(BuiltinArgumentKind::Real,
                                  BuiltinContainerKind::RowVector, {4}, 4)},
                           "Plus__", true);
    } catch (const std::invalid_argument& error) {
      rejected = builtin_error_message("Plus__", error);
    }
    if (rejected != "add: a (1, 3) and b (1, 4) must match in size") {
      ++failures;
      std::printf("FAIL var operator size mismatch message: %s\n",
                  rejected.c_str());
    }
  }
  {
    const BuiltinSpec* bessel = builtin_spec("bessel_first_kind", 2);
    const BuiltinLayout layout =
        builtin_layout(*bessel,
                       {shape(BuiltinArgumentKind::Integer,
                              BuiltinContainerKind::Array, {2, 3}, 6),
                        shape(BuiltinArgumentKind::Real,
                              BuiltinContainerKind::Matrix, {2, 3}, 6)},
                       "bessel_first_kind", false);
    if (layout.lanes != 6 || layout.result_argument != 1 ||
        layout.integer_matrix_rows != 2 || layout.integer_matrix_cols != 3) {
      ++failures;
      std::printf("FAIL mixed matrix/array BuiltinLayout\n");
    }
  }
  {
    const BuiltinSpec* softmax = builtin_spec("softmax", 1);
    const BuiltinLayout layout =
        builtin_layout(*softmax,
                       {shape(BuiltinArgumentKind::Real,
                              BuiltinContainerKind::Vector, {4}, 4)},
                       "softmax", false);
    if (layout.lanes != 4) {
      ++failures;
      std::printf("FAIL whole-value BuiltinLayout\n");
    }
  }
}

// The plan choke point must refuse parameter-dependent input outside a
// fixed activity mask rather than let a kernel drop its partial silently.
// Every backend builds its plan here, so this one guard covers them all.
static void check_density_activity_guard() {
  using namespace stanli;
  DensitySpec spec;
  spec.opcode = OP_LKJ_CORR_LPDF;
  spec.arity = 2;
  spec.integer_args = 0;
  spec.shape = DensityShape::FirstMatrixRows;
  spec.activity_mask = 0x1;
  std::vector<DensityCallArgument> args(2);
  args[0].shape.container = FunctionContainerKind::Matrix;
  args[0].shape.dimensions = {2, 2};
  args[0].shape.storage_size = 4;
  args[0].data_only = false;
  args[0].active = true;
  args[1].shape.container = FunctionContainerKind::Scalar;
  args[1].scalar = true;
  args[1].data_only = false;
  args[1].active = true;  // outside the 0x1 mask: must refuse
  bool threw = false;
  try {
    density_call_plan(spec, args, false);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!threw) {
    ++failures;
    std::printf("FAIL activity guard: out-of-mask activity was planned\n");
  }
  args[1].data_only = true;
  args[1].active = false;  // within the mask: must still plan
  try {
    density_call_plan(spec, args, false);
  } catch (const std::exception& error) {
    ++failures;
    std::printf("FAIL activity guard: in-mask plan threw: %s\n", error.what());
  }
}

// DensityCallPlan::integer_slots names every idata position that holds an
// integer argument's value, for each density whose integer arguments a
// planned OP_RUNTIME_INT_DENSITY call may read at run time: planning with
// other integers changes only those positions.
static void check_density_integer_slots() {
  using namespace stanli;
  const auto real = [](int64_t n) {
    DensityCallArgument a;
    a.shape.value = FunctionArgumentKind::Real;
    a.shape.container =
        n == 0 ? FunctionContainerKind::Scalar : FunctionContainerKind::Vector;
    if (n > 0) a.shape.dimensions = {n};
    a.shape.storage_size = n == 0 ? 1 : n;
    a.scalar = n == 0;
    return a;
  };
  int planned = 0;
  for (const FunctionSpec& fs : function_specs()) {
    const DensitySpec* spec = fs.density();
    if (spec == nullptr || spec->integer_args < 1 ||
        spec->evaluation != DensityEvaluationPolicy::GraphKernel ||
        spec->glm_layout || spec->shape == DensityShape::PoissonBinomial)
      continue;
    const int n_real = spec->arity - spec->integer_args;
    // Every real argument a scalar; the first a vector of 3; all vectors.
    for (int config = 0; config < 3; ++config) {
      const auto plan_with = [&](int base, DensityCallPlan* out) {
        std::vector<DensityCallArgument> args;
        for (int k = 0; k < spec->integer_args; ++k)
          args.push_back(integer_density_argument({base + 4 * k}, true, true));
        for (int k = 0; k < n_real; ++k)
          args.push_back(real(config == 2 || (config == 1 && k == 0) ? 3 : 0));
        try {
          *out = density_call_plan(*spec, args, false);
        } catch (const std::exception&) {
          return false;
        }
        return true;
      };
      DensityCallPlan a, b;
      if (!plan_with(1, &a)) continue;
      const std::string at =
          std::string(fs.name) + " config " + std::to_string(config);
      if (!plan_with(2, &b)) {
        ++failures;
        std::printf("FAIL integer slots %s: plans only some integers\n",
                    at.c_str());
        continue;
      }
      ++planned;
      if (a.idata.size() != b.idata.size() || a.variant != b.variant ||
          a.activity_mask != b.activity_mask ||
          a.empty_result != b.empty_result ||
          a.integer_slots != b.integer_slots) {
        ++failures;
        std::printf("FAIL integer slots %s: plans differ\n", at.c_str());
        continue;
      }
      std::vector<bool> slot(a.idata.size(), false);
      for (const auto& [pos, from] : a.integer_slots) {
        if (pos < 0 || (size_t)pos >= a.idata.size() || from < 0 ||
            from >= spec->integer_args ||
            a.idata[(size_t)pos] != 1 + 4 * from ||
            b.idata[(size_t)pos] != 2 + 4 * from) {
          ++failures;
          std::printf("FAIL integer slots %s: slot %d does not hold %d\n",
                      at.c_str(), pos, from);
        } else {
          slot[(size_t)pos] = true;
        }
      }
      for (size_t pos = 0; pos < a.idata.size(); ++pos)
        if (!slot[pos] && a.idata[pos] != b.idata[pos]) {
          ++failures;
          std::printf("FAIL integer slots %s: idata[%zu] is no slot\n",
                      at.c_str(), pos);
        }
    }
  }
  if (planned < 20) {
    ++failures;
    std::printf("FAIL integer slots: only %d plans checked\n", planned);
  }
}

static std::vector<int> testutil_vectorized(int width,
                                            const std::vector<int>& counts,
                                            int array_mask) {
  std::vector<int> idata;
  stanli::append_vectorized_layout(idata, width, counts, array_mask);
  return idata;
}

// Each density idata layout as density_call_plan writes it and the one
// decoder its kernels read it with.
static void check_density_layouts() {
  using namespace stanli;
  const auto fail = [](const char* what) {
    ++failures;
    std::printf("FAIL %s\n", what);
  };
  const auto throws = [](auto&& f) {
    try {
      f();
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };

  // A language int broadcasts; a one-element array is a container.
  const std::vector<int> packed = pack_all_integer_density_arguments(
      {{{3}, true}, {{3}, false}, {{1, 2}, false}});
  const IntGroups groups = int_groups(packed.data(), (int64_t)packed.size(), 3);
  if (!groups.group[0].scalar || groups.group[0].count != 1 ||
      groups.group[0].at(5) != 3)
    fail("scalar integer group");
  if (groups.group[1].scalar || groups.group[1].count != 1)
    fail("one-element integer array");
  if (groups.group[2].scalar || groups.group[2].count != 2 ||
      groups.group[2].at(1) != 2)
    fail("integer array group");
  const std::vector<int> scalar_pair{2, 1, 2, 1};
  if (!throws([&] { int_groups(scalar_pair.data(), 4, 1); }))
    fail("a scalar group of two values is refused");
  if (!throws([&] { int_groups(packed.data(), (int64_t)packed.size(), 2); }))
    fail("integer groups past the last argument are refused");

  const auto shape = [](FunctionArgumentKind kind, FunctionContainerKind c,
                        std::vector<int64_t> dims) {
    int64_t size = 1;
    for (int64_t d : dims) size *= d;
    return make_function_shape(kind, c, FunctionContainerKind::Scalar,
                               std::move(dims), size);
  };
  const auto real = [&](FunctionContainerKind c, std::vector<int64_t> dims) {
    DensityCallArgument a;
    a.shape = shape(FunctionArgumentKind::Real, c, std::move(dims));
    return a;
  };

  // normal_id_glm: a row_vector design is the GLM flag, as for the integer
  // GLMs, and nothing else in idata says so.
  const FunctionSpec* nid = function_spec("normal_id_glm_lpdf", 5, uint64_t{0},
                                          FunctionArgumentKind::Real);
  if (nid == nullptr || nid->density() == nullptr) {
    fail("normal_id_glm spec");
    return;
  }
  for (bool row : {false, true}) {
    const std::vector<DensityCallArgument> args{
        real(FunctionContainerKind::Vector, {row ? 1 : 4}),
        row ? real(FunctionContainerKind::RowVector, {3})
            : real(FunctionContainerKind::Matrix, {4, 3}),
        real(FunctionContainerKind::Scalar, {}),
        real(FunctionContainerKind::Vector, {3}),
        real(FunctionContainerKind::Scalar, {})};
    const DensityCallPlan plan =
        density_call_plan(*nid->density(), args, false);
    const GlmLayout glm =
        glm_layout(plan.idata.data(), (int64_t)plan.idata.size());
    if (glm.row_vector_design() != row || glm.rows != (row ? 1 : 4) ||
        glm.cols != 3 || glm.n_outcomes != 0 ||
        plan.idata.size() != (size_t)kGlmHeader)
      fail(row ? "normal_id_glm row_vector design"
               : "normal_id_glm matrix design");
  }

  // multi_normal: a bare vector and an array of one vector are different
  // overloads, so the layout keeps them apart.
  const FunctionSpec* mn = function_spec("multi_normal_lpdf", 3, uint64_t{0},
                                         FunctionArgumentKind::Real);
  if (mn == nullptr || mn->density() == nullptr) {
    fail("multi_normal spec");
    return;
  }
  for (bool array : {false, true}) {
    DensityCallArgument y = real(FunctionContainerKind::Vector, {2});
    if (array) {
      y.shape = make_function_shape(FunctionArgumentKind::Real,
                                    FunctionContainerKind::Array,
                                    FunctionContainerKind::Vector, {1, 2}, 2);
      y.shape.array_depth = 1;
    }
    const DensityCallPlan plan =
        density_call_plan(*mn->density(),
                          {y, real(FunctionContainerKind::Vector, {2}),
                           real(FunctionContainerKind::Matrix, {2, 2})},
                          false);
    const VectorizedLayout v =
        vectorized_layout(plan.idata.data(), (int64_t)plan.idata.size(), 2);
    if (v.width != 2 || v.count[0] != 1 || v.count[1] != 1 ||
        v.is_array(0) != array || v.is_array(1))
      fail(array ? "array of one vector" : "bare vector");
  }
  const std::vector<int> bare_two = testutil_vectorized(2, {2, 1}, 0);
  if (!throws([&] {
        vectorized_layout(bare_two.data(), (int64_t)bare_two.size(), 2);
      }))
    fail("a bare vector counting two is refused");
}

// The GLM kernels see only a length, so a one-element vector looks like a
// scalar to them. density_call_plan must reject one wherever Stan Math does,
// with Stan Math's message. Each case gives a plan its argument shapes and
// calls the Stan Math function with those same shapes.
static void check_glm_singleton_vectors() {
  using namespace stanli;
  using Vec = Eigen::VectorXd;
  using Mat = Eigen::MatrixXd;
  const auto real = [](FunctionContainerKind c, std::vector<int64_t> dims) {
    DensityCallArgument a;
    int64_t size = 1;
    for (int64_t d : dims) size *= d;
    a.shape = make_function_shape(FunctionArgumentKind::Real, c,
                                  FunctionContainerKind::Scalar,
                                  std::move(dims), size);
    return a;
  };
  const auto scalar = [&] { return real(FunctionContainerKind::Scalar, {}); };
  const auto vec = [&](int64_t n) {
    return real(FunctionContainerKind::Vector, {n});
  };
  const auto mat = [&](int64_t r, int64_t c) {
    return real(FunctionContainerKind::Matrix, {r, c});
  };
  const auto ints = [](std::vector<int> v, bool is_scalar) {
    return integer_density_argument(std::move(v), is_scalar, true);
  };
  const auto plan_error = [](const char* name,
                             const std::vector<DensityCallArgument>& args) {
    const FunctionSpec* spec =
        function_spec(name, args.size(), FunctionFamily::Density);
    if (spec == nullptr || spec->density() == nullptr)
      return std::string("no spec");
    try {
      density_call_plan(*spec->density(), args, false);
    } catch (const DensitySizeError& e) {
      return std::string(name) + ": " + e.what();
    } catch (const std::exception& e) {
      return std::string("not a size error: ") + e.what();
    }
    return std::string();
  };
  const auto stan_error = [](auto&& f) {
    try {
      f();
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  const auto check_case = [&](const std::string& what, const std::string& got,
                              const std::string& want) {
    if (want.empty()) {
      ++failures;
      std::printf("FAIL %s: Stan Math accepts the reference call\n",
                  what.c_str());
    }
    if (got != want) {
      ++failures;
      std::printf("FAIL %s\n  plan: %s\n  Stan: %s\n", what.c_str(),
                  got.c_str(), want.c_str());
    }
  };
  const Vec v1 = Vec::Constant(1, 0.5), v2 = Vec::Constant(2, 0.5);
  const Mat x32 = Mat::Constant(3, 2, 0.1);
  const std::vector<int> y3{1, 0, 1};

  // normal_id_glm's y and sigma, and its intercept.
  check_case("normal_id_glm vector[1] y",
             plan_error("normal_id_glm_lpdf",
                        {vec(1), mat(3, 2), scalar(), vec(2), scalar()}),
             stan_error([&] {
               stan::math::normal_id_glm_lpdf(v1, x32, 0.5, v2, 1.0);
             }));
  check_case("normal_id_glm vector[1] sigma",
             plan_error("normal_id_glm_lpdf",
                        {vec(3), mat(3, 2), scalar(), vec(2), vec(1)}),
             stan_error([&] {
               stan::math::normal_id_glm_lpdf(Vec::Constant(3, 0.5), x32, 0.5,
                                              v2, v1);
             }));
  check_case("normal_id_glm vector[1] alpha",
             plan_error("normal_id_glm_lpdf",
                        {vec(3), mat(3, 2), vec(1), vec(2), scalar()}),
             stan_error([&] {
               stan::math::normal_id_glm_lpdf(Vec::Constant(3, 0.5), x32, v1,
                                              v2, 1.0);
             }));
  // The integer GLMs' intercept, and neg_binomial_2_log_glm's phi.
  check_case(
      "poisson_log_glm vector[1] alpha",
      plan_error("poisson_log_glm_lpmf",
                 {ints(y3, false), mat(3, 2), vec(1), vec(2)}),
      stan_error([&] { stan::math::poisson_log_glm_lpmf(y3, x32, v1, v2); }));
  check_case("bernoulli_logit_glm vector[1] alpha",
             plan_error("bernoulli_logit_glm_lpmf",
                        {ints(y3, false), mat(3, 2), vec(1), vec(2)}),
             stan_error([&] {
               stan::math::bernoulli_logit_glm_lpmf(y3, x32, v1, v2);
             }));
  check_case("neg_binomial_2_log_glm vector[1] phi",
             plan_error("neg_binomial_2_log_glm_lpmf",
                        {ints(y3, false), mat(3, 2), scalar(), vec(2), vec(1)}),
             stan_error([&] {
               stan::math::neg_binomial_2_log_glm_lpmf(y3, x32, 0.5, v2, v1);
             }));
  check_case("neg_binomial_2_log_glm vector[1] alpha",
             plan_error("neg_binomial_2_log_glm_lpmf",
                        {ints(y3, false), mat(3, 2), vec(1), vec(2), scalar()}),
             stan_error([&] {
               stan::math::neg_binomial_2_log_glm_lpmf(y3, x32, v1, v2, 1.0);
             }));
  check_case(
      "binomial_logit_glm vector[1] alpha",
      plan_error("binomial_logit_glm_lpmf",
                 {ints(y3, false), ints(y3, false), mat(3, 2), vec(1), vec(2)}),
      stan_error(
          [&] { stan::math::binomial_logit_glm_lpmf(y3, y3, x32, v1, v2); }));
}

// A density's size check must name the arguments, and report the message,
// that its Stan Math function does. Every argument is a container of size 2
// except the probed one, of size 1, so the function reports the first named
// container and the first one whose size differs. Functions without a check
// are not called: Stan Math reads past a short container there.
static int probed_size_checks = 0;

template <size_t... I, size_t... J, typename F>
static void call_density(F&& f, const std::vector<std::vector<int>>& ints,
                         const std::vector<std::vector<double>>& reals,
                         std::index_sequence<I...>, std::index_sequence<J...>) {
  (void)f(ints[I]..., reals[J]...);
}

template <size_t NInt, size_t NReal, typename F>
static void probe_density_sizes(const char* name, F&& f) {
  using namespace stanli;
  const FunctionSpec* spec =
      function_spec(name, NInt + NReal, FunctionFamily::Density);
  if (spec == nullptr || spec->density() == nullptr) {
    ++failures;
    std::printf("FAIL size check probe: %s is not registered\n", name);
    return;
  }
  const DensitySizeCheck* check = spec->density()->size_check;
  if (check == nullptr) return;
  ++probed_size_checks;
  for (const DensitySizeName& probed : check->arguments) {
    std::vector<std::vector<int>> ints(NInt, std::vector<int>(2, 1));
    std::vector<std::vector<double>> reals(NReal, std::vector<double>(2, 0.5));
    std::vector<DensityCallArgument> arguments(NInt + NReal);
    for (size_t k = 0; k < NInt + NReal; ++k) {
      const size_t size = (int)k == probed.argument ? 1 : 2;
      if (k < NInt) {
        ints[k].resize(size, 1);
        arguments[k] = integer_density_argument(ints[k], false, true);
      } else {
        reals[k - NInt].resize(size, 0.5);
        arguments[k].shape.container = FunctionContainerKind::Array;
        arguments[k].shape.dimensions = {(int64_t)size};
        arguments[k].shape.storage_size = (int64_t)size;
      }
    }
    // The plan's message leaves out the function name, which the backends
    // add; a few Stan Math functions report another one (the cdf of
    // skew_double_exponential says skew_double_exponential_lcdf).
    std::string want, got;
    try {
      call_density(f, ints, reals, std::make_index_sequence<NInt>{},
                   std::make_index_sequence<NReal>{});
    } catch (const std::invalid_argument& error) {
      want = error.what();
      want.erase(0, want.find(": ") + 2);
    }
    try {
      (void)density_call_plan(*spec->density(), arguments, false);
    } catch (const DensitySizeError& error) {
      got = error.what();
    } catch (const std::exception&) {
    }
    if (want.empty() || got != want) {
      ++failures;
      std::printf(
          "FAIL %s size check for %s:\n  Stan Math: %s\n  plan:      %s\n",
          name, probed.name, want.c_str(), got.c_str());
    }
  }
}

static void check_density_size_names() {
  using namespace stanli;
#define STANLI_PROBE(code, fn, n, ...) \
  probe_density_sizes<0, n>(           \
      #fn, [](const auto&... a) { return stan::math::fn(a...); });
#define STANLI_PROBE_INT(code, fn, nreal, ...) \
  probe_density_sizes<1, nreal>(               \
      #fn, [](const auto&... a) { return stan::math::fn(a...); });
#define STANLI_PROBE_TWO_INT(code, fn, nreal, ...) \
  probe_density_sizes<2, nreal>(                   \
      #fn, [](const auto&... a) { return stan::math::fn(a...); });
  STANLI_SCALAR_DENSITY_LIST(STANLI_PROBE)
  STANLI_SCALAR_CDF_LIST(STANLI_PROBE)
  STANLI_TAIL_CDF_LIST(STANLI_PROBE)
  STANLI_INT_DENSITY_LIST(STANLI_PROBE_INT)
  STANLI_INT_CDF_LIST(STANLI_PROBE_INT)
  STANLI_TAIL_INT_CDF_LIST(STANLI_PROBE_INT)
  STANLI_TWO_INT_CDF_LIST(STANLI_PROBE_TWO_INT)
  STANLI_PROBE_INT(0, poisson_lpmf, 1, 0)
  STANLI_PROBE_INT(0, poisson_log_lpmf, 1, 0)
  STANLI_PROBE_INT(0, bernoulli_lpmf, 1, 0)
  STANLI_PROBE_INT(0, bernoulli_logit_lpmf, 1, 0)
  STANLI_PROBE_INT(0, neg_binomial_2_lpmf, 2, 0)
  STANLI_PROBE_TWO_INT(0, binomial_lpmf, 1, 0)
  STANLI_PROBE_TWO_INT(0, binomial_logit_lpmf, 1, 0)
  STANLI_PROBE_TWO_INT(0, beta_binomial_lpmf, 2, 0)
  STANLI_PROBE(0, wiener_lpdf, 5, 0)
#undef STANLI_PROBE
#undef STANLI_PROBE_INT
#undef STANLI_PROBE_TWO_INT
  for (const char* name : {"ordered_logistic_lpmf", "ordered_probit_lpmf"})
    probe_density_sizes<1, 2>(
        name, [name](const std::vector<int>& y, const std::vector<double>& eta,
                     const std::vector<double>& c) {
          const Eigen::Map<const Eigen::VectorXd> eta_v(eta.data(), eta.size());
          const Eigen::VectorXd c_v = Eigen::VectorXd::LinSpaced(2, -1.0, 1.0);
          (void)c;
          return std::string(name) == "ordered_logistic_lpmf"
                     ? stan::math::ordered_logistic_lpmf(y, eta_v, c_v)
                     : stan::math::ordered_probit_lpmf(y, eta_v, c_v);
        });
  int registered = 0;
  for (const FunctionSpec& spec : function_specs())
    if (spec.density() != nullptr && spec.density()->size_check != nullptr)
      ++registered;
  if (registered != probed_size_checks) {
    ++failures;
    std::printf("FAIL size checks: %d registered, %d probed\n", registered,
                probed_size_checks);
  }
}

int main() {
  using namespace stanli;
  check_density_layouts();
  check_glm_singleton_vectors();
  check_density_integer_slots();
  check_density_size_names();
  std::set<std::string> keys;
  std::set<const FunctionSpec*> canonical_entries;
  size_t builtin_count = 0;
  size_t density_count = 0;
  for (const FunctionSpec& spec : function_specs()) {
    canonical_entries.insert(&spec);
    uint64_t integer_arguments = 0;
    std::string key = std::string(spec.name) + "/";
    for (size_t k = 0; k < spec.arity(); ++k) {
      const FunctionArgumentKind kind = spec.argument_kind(k);
      key += kind == FunctionArgumentKind::Integer ? "i" : "r";
      if (kind == FunctionArgumentKind::Integer)
        integer_arguments |= uint64_t{1} << k;
    }
    key += spec.result() == FunctionArgumentKind::Integer ? "/i" : "/r";
    if (!keys.insert(key).second) {
      std::printf("FAIL duplicate function registry entry %s\n", key.c_str());
      return 1;
    }
    if (function_spec(spec.name, spec.arity(), integer_arguments,
                      spec.result()) != &spec) {
      std::printf("FAIL lookup identity %s\n", key.c_str());
      return 1;
    }
    for (size_t k = 0; k < spec.arity(); ++k) (void)spec.argument_kind(k);
    if (spec.family() == FunctionFamily::Builtin) {
      ++builtin_count;
      if (spec.builtin() == nullptr || spec.density() != nullptr) return 1;
      const BuiltinSpec& builtin = *spec.builtin();
      if (spec.opcode() != builtin.opcode || spec.arity() != builtin.arity ||
          spec.activity_mask() != builtin.activity_mask ||
          spec.result() != builtin.result)
        return 1;
    } else {
      ++density_count;
      if (spec.builtin() != nullptr || spec.density() == nullptr) return 1;
      const DensitySpec& density = *spec.density();
      if (spec.opcode() != density.opcode ||
          spec.arity() != static_cast<size_t>(density.arity) ||
          spec.activity_mask() != density.activity_mask ||
          spec.result() != FunctionArgumentKind::Real)
        return 1;
    }
  }
  if (builtin_count != function_specs(FunctionFamily::Builtin).size() ||
      density_count != function_specs(FunctionFamily::Density).size() ||
      builtin_count == 0 || density_count == 0) {
    std::printf("FAIL registry family counts\n");
    return 1;
  }
  std::set<const FunctionSpec*> family_entries;
  for (const FunctionSpec* spec : function_specs(FunctionFamily::Builtin)) {
    if (spec == nullptr || spec->family() != FunctionFamily::Builtin ||
        spec->builtin() == nullptr || !family_entries.insert(spec).second)
      return 1;
  }
  for (const FunctionSpec* spec : function_specs(FunctionFamily::Density)) {
    if (spec == nullptr || spec->family() != FunctionFamily::Density ||
        spec->density() == nullptr || !family_entries.insert(spec).second)
      return 1;
  }
  if (family_entries != canonical_entries) {
    std::printf("FAIL family views do not reference canonical storage\n");
    return 1;
  }
  const FunctionSpec* softmax =
      function_spec("softmax", 1, 0, FunctionArgumentKind::Real);
  const FunctionSpec* normal =
      function_spec("normal_lpdf", 3, 0, FunctionArgumentKind::Real);
  if (softmax == nullptr || softmax->family() != FunctionFamily::Builtin ||
      normal == nullptr || normal->family() != FunctionFamily::Density ||
      function_spec("normal_lpdf", 2, 0, FunctionArgumentKind::Real) !=
          nullptr) {
    std::printf("FAIL representative unified lookup\n");
    return 1;
  }
  const FunctionSpec* categorical_name =
      function_spec("categorical_lpmf", 2, 1, FunctionArgumentKind::Real);
  const FunctionSpec* categorical_logit =
      function_spec("categorical_logit_lpmf", 2, 1, FunctionArgumentKind::Real);
  if (!function_registered("abs") || !function_arity_registered("abs", 1) ||
      function_arity_registered("abs", 2) ||
      function_spec("abs", 1, FunctionFamily::Builtin) == nullptr ||
      function_spec("normal_lpdf", FunctionFamily::Density) == nullptr ||
      categorical_name == nullptr || categorical_logit == nullptr ||
      categorical_name == categorical_logit ||
      categorical_name->opcode() != categorical_logit->opcode()) {
    std::printf("FAIL indexed compatibility lookup\n");
    return 1;
  }
  if (function_spec("abs", 1, 1, FunctionArgumentKind::Integer) == nullptr ||
      function_spec("abs", 1, 1, FunctionArgumentKind::Real)->result() !=
          FunctionArgumentKind::Integer ||
      function_spec("choose", 2, 0, FunctionArgumentKind::Integer) != nullptr ||
      function_spec("choose", 2, 3, FunctionArgumentKind::Integer) == nullptr ||
      function_spec("normal_lpdf", 3, 1, FunctionArgumentKind::Real) ==
          nullptr) {
    std::printf("FAIL overload kind matching\n");
    return 1;
  }
  mir::Expr untyped_choose;
  untyped_choose.name = "choose";
  untyped_choose.args.resize(2);
  untyped_choose.args[0].unsized = {0, mir::UnsizedLeaf::Int};
  untyped_choose.args[1].unsized = {0, mir::UnsizedLeaf::Int};
  if (function_spec(untyped_choose) == nullptr) {
    std::printf("FAIL missing result metadata lookup\n");
    return 1;
  }
  mir::Expr complex_abs;
  complex_abs.name = "abs";
  complex_abs.unsized.leaf = mir::UnsizedLeaf::Real;
  complex_abs.args.resize(1);
  complex_abs.args[0].unsized.leaf = mir::UnsizedLeaf::Complex;
  if (function_spec(complex_abs) != nullptr) {
    std::printf("FAIL complex overload matched numeric registry\n");
    return 1;
  }
  const auto call = [](std::string name, std::vector<mir::Expr> args) {
    mir::Expr e;
    e.kind = mir::Expr::FunApp;
    e.name = std::move(name);
    e.args = std::move(args);
    e.unsized.leaf = mir::UnsizedLeaf::Int;
    return e;
  };
  mir::Expr integer;
  integer.kind = mir::Expr::LitInt;
  integer.unsized.leaf = mir::UnsizedLeaf::Int;
  const auto integer_negated = call("PMinus__", {integer});
  if (function_spec(call("PMinus__", {integer_negated}))->result() !=
      FunctionArgumentKind::Integer) {
    std::printf("FAIL nested integer negation lost its integer overload\n");
    return 1;
  }
  auto integer_array = integer;
  integer_array.kind = mir::Expr::Var;
  integer_array.unsized.depth = 1;
  // Integer sum is lowered separately and has no integer registry entry.
  // Its real registry overload must not override valid integer metadata.
  if (function_spec(call("PMinus__", {call("sum", {integer_array})}))
          ->result() != FunctionArgumentKind::Integer) {
    std::printf("FAIL unregistered integer reduction became real\n");
    return 1;
  }
  auto promoted = integer_negated;
  promoted.promoted = true;
  promoted.unsized.leaf = mir::UnsizedLeaf::Real;
  auto user_call = call("f", {integer});
  user_call.fn_lib = mir::Expr::Lib::UserDefined;
  if (function_spec(call("PMinus__", {promoted}))->result() !=
          FunctionArgumentKind::Real ||
      function_spec(call("PMinus__", {user_call}))->result() !=
          FunctionArgumentKind::Integer) {
    std::printf("FAIL promotion or user-function result metadata ignored\n");
    return 1;
  }
  const auto scalar_shape = [](FunctionArgumentKind kind) {
    return make_function_shape(kind, FunctionContainerKind::Scalar,
                               FunctionContainerKind::Scalar, {}, 1);
  };
  const FunctionSpec* bernoulli = function_spec(
      "bernoulli_lpmf", 2, uint64_t{1}, FunctionArgumentKind::Real);
  if (bernoulli == nullptr || bernoulli->density() == nullptr) return 1;
  const DensityCallPlan bernoulli_plan = density_call_plan(
      *bernoulli->density(),
      {{scalar_shape(FunctionArgumentKind::Integer), {1}, true, true, false},
       {make_function_shape(FunctionArgumentKind::Real,
                            FunctionContainerKind::Vector,
                            FunctionContainerKind::Scalar, {3}, 3),
        {},
        false,
        false,
        true}},
      true);
  if (bernoulli_plan.idata != std::vector<int>({1, 1, 1}) ||
      bernoulli_plan.activity_mask != 1 ||
      bernoulli_plan.variant != uint8_t{0x81}) {
    std::printf("FAIL shared density scalar-outcome plan\n");
    return 1;
  }
  const FunctionSpec* categorical = function_spec(
      "categorical_lpmf", 2, uint64_t{1}, FunctionArgumentKind::Real);
  if (categorical == nullptr || categorical->density() == nullptr) return 1;
  const DensityCallPlan categorical_plan = density_call_plan(
      *categorical->density(),
      {{scalar_shape(FunctionArgumentKind::Integer), {}, true, true, false},
       {make_function_shape(FunctionArgumentKind::Real,
                            FunctionContainerKind::Vector,
                            FunctionContainerKind::Scalar, {2}, 2),
        {},
        false,
        false,
        true}},
      false);
  if (categorical_plan.variant !=
          uint8_t{kCategoricalArgAutodiff | kCategoricalScalarOutcome} ||
      categorical_plan.activity_mask != 2) {
    std::printf("FAIL shared categorical density plan\n");
    return 1;
  }
  bool refused = false;
  try {
    (void)evaluate_integer_binary_builtin(OP_DIV, 1, 0);
  } catch (const std::domain_error&) {
    refused = true;
  }
  if (!refused) {
    std::printf("FAIL integer division by zero was not refused\n");
    return 1;
  }
  // Stan's int arithmetic, as every evaluator computes it: two's-complement
  // wrapping, division truncated toward zero, and Stan Math's errors for a
  // zero divisor.
  {
    constexpr int kMax = std::numeric_limits<int>::max();
    constexpr int kMin = std::numeric_limits<int>::min();
    const auto message = [](auto&& evaluate) {
      try {
        (void)evaluate();
      } catch (const std::domain_error& e) {
        return std::string(e.what());
      }
      return std::string("no error");
    };
    const bool ok =
        evaluate_integer_binary_builtin(OP_ADD, kMax, 1) == kMin &&
        evaluate_integer_binary_builtin(OP_SUB, kMin, 1) == kMax &&
        evaluate_integer_binary_builtin(OP_MUL, kMax, 2) == -2 &&
        evaluate_integer_binary_builtin(OP_DIV, -7, 2) == -3 &&
        evaluate_integer_binary_builtin(OP_DIV, 7, -2) == -3 &&
        evaluate_integer_binary_builtin(OP_DIV, kMin, -1) == kMin &&
        int_arith(IntOp::Mod, -7, 2) == -1 &&
        int_arith(IntOp::Mod, 7, -2) == 1 &&
        int_arith(IntOp::Mod, kMin, -1) == 0 && int_negate(kMin) == kMin &&
        message([] { return evaluate_integer_binary_builtin(OP_DIV, 1, 0); }) ==
            "divide: denominator is 0" &&
        message([] { return int_arith(IntOp::Mod, 1, 0); }) ==
            "modulus: divisor is 0";
    if (!ok) {
      std::printf("FAIL Stan integer arithmetic\n");
      return 1;
    }
  }
  const FunctionSpec* head_ints =
      function_spec("head", 2, uint64_t{3}, FunctionArgumentKind::Integer);
  if (head_ints == nullptr ||
      head_ints->argument_kind(0) != FunctionArgumentKind::Integer) {
    std::printf("FAIL exact integer overload lost to a promoted one\n");
    return 1;
  }
  check_builtin_layouts();
  check_density_activity_guard();
  return finish("test_function_registry");
}
