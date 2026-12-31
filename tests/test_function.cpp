#include <stanli/function.hpp>
#include <stanli/capi.h>
#include <cstdlib>
#include "build_expectations.hpp"
#include "expect.hpp"
#include "stdout_capture.hpp"

#include <atomic>
#include <thread>

#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool condition, const char* message) {
  if (!condition) {
    ++failures;
    std::printf("FAIL %s\n", message);
  }
}

template <typename F>
void throws_with(F&& f, const std::string& needle, const char* message) {
  try {
    f();
    check(false, message);
  } catch (const std::exception& e) {
    check(std::string(e.what()).find(needle) != std::string::npos, message);
  }
}

stanli::DataMap::Entry compiled_call(stanli::Function& function,
                                     const stanli::DataMap& args) {
  function.set_execution_report(true);
  stanli_test::StdoutCapture diagnostic(stderr);
  auto result = function(args);
  const auto report = diagnostic.finish();
  const bool compiled =
      report.find("\"value_engine\":\"stanlir\"") != std::string::npos &&
      report.find("\"interpreter_events\":[]") != std::string::npos &&
      report.find("\"event\":") == std::string::npos;
  if (!compiled)
    std::fprintf(stderr, "Unexpected selection: %s", report.c_str());
  check(compiled, "compiled first/repeated call has no interpreter entry");
  return result;
}

void typed_boundary(const std::string& mir) {
  char err[8192] = {};
  auto* f =
      stanli_function_new_from_mir(mir.c_str(), "choose", err, sizeof(err));
  check(f != nullptr, "typed boundary constructs from MIR");
  if (!f) return;
  double x = 4.0;
  int first = 1;
  stanli_function_argument args[] = {
      {"x", 0, &x, nullptr, 1, nullptr, 0},
      {"first", 1, nullptr, &first, 1, nullptr, 0}};
  double result = 0;
  const auto writer = [](void* context, int is_int, const double* reals,
                         size_t real_size, const int*, size_t, const int64_t*,
                         size_t dim_size) -> int {
    if (is_int || real_size != 1 || dim_size != 0) return 1;
    *static_cast<double*>(context) = reals[0];
    return 0;
  };
  const auto call = [&] {
    return stanli_function_call_values(f, args, 2, writer, &result, err,
                                       sizeof(err));
  };
  check(call() == 0 && result == 8.0,
        "typed boundary real and integer scalars");
  args[0].size = 0;
  check(call() != 0, "typed boundary rejects invalid scalar length");
  args[0].size = 1;
  args[1].ints = nullptr;
  check(call() != 0, "typed boundary rejects null nonempty integer buffer");
  args[1].ints = &first;
  args[0].is_int = 2;
  check(call() != 0, "typed boundary rejects invalid type discriminator");
  args[0].is_int = 0;
  args[0].name = "first";
  check(call() != 0, "typed boundary rejects duplicate names");
  args[0].name = "x";
  args[0].dim_size = 1;
  check(call() != 0, "typed boundary rejects null dimension buffer");
  int64_t dims[] = {-1, 2};
  args[0].dims = dims;
  check(call() != 0, "typed boundary rejects negative dimensions");
  dims[0] = std::numeric_limits<int64_t>::max();
  args[0].dim_size = 2;
  check(call() != 0, "typed boundary rejects overflowing dimensions");
  args[0].dims = nullptr;
  args[0].dim_size = 0;
  check(call() == 0 && result == 8.0, "typed boundary recovers after errors");
  check(stanli_function_call_values(f, nullptr, 2, writer, &result, err,
                                    sizeof(err)) != 0,
        "typed boundary rejects null argument table");
  stanli_function_free(f);
}

}  // namespace

int main() {
  using stanli::DataMap;
  using stanli::Function;
  if (!embedded_stanc_matches_build()) return 1;

  try {
    const std::string source = slurp("tests/fixtures/standalone_compiled.stan");
    // The MIR constructor works in every runtime build, including developer
    // builds which deliberately omit the embedded source compiler.
    Function cached =
        Function::from_mir(slurp("tests/fixtures/early_return.mir"), "choose");
    DataMap cached_args;
    cached_args.set_real("x", 4.0);
    cached_args.set_int("first", 1);
    check(cached(cached_args).r == std::vector<double>({8.0}),
          "cached MIR function call");
    typed_boundary(slurp("tests/fixtures/early_return.mir"));

    Function hypergeometric = Function::from_mir(
        slurp("tests/fixtures/hypergeometric_1f0.mir"), "coverage");
    DataMap hypergeometric_args;
    hypergeometric_args.set_real("a", 1.0);
    for (double z : {0.5, 0.0, -0.5}) {
      hypergeometric_args.set_real("z", z);
      check(compiled_call(hypergeometric, hypergeometric_args).r ==
                std::vector<double>{1.0 / (1.0 - z)},
            "standalone hypergeometric_1F0 reads current arguments");
    }
    for (double z : {-1.1, -1.0, 1.0, 1.1}) {
      hypergeometric_args.set_real("z", z);
      throws_with([&] { hypergeometric(hypergeometric_args); },
                  "hypergeometric_1F0", "hypergeometric domain rejection");
    }
    hypergeometric_args.set_real("z", 0.5);
    check(compiled_call(hypergeometric, hypergeometric_args).r ==
              std::vector<double>{2.0},
          "compiled hypergeometric recovers after rejection");

    if (!stanli_has_embedded_stanc()) {
      throws_with([&] { Function unavailable(source, "affine"); },
                  "does not embed stanc3",
                  "source constructor reports unavailable compiler");
      return finish("test_function");
    }

    // A tuple argument is one argument per leaf, named by its formal's
    // leaves, and a tuple result is one result per leaf.
    Function tupled(
        "functions {\n"
        "  tuple(real, vector) scaled(real x, tuple(real, int) p) {\n"
        "    return (x * p.1, rep_vector(x, p.2));\n"
        "  }\n"
        "}\n",
        "scaled");
    DataMap tuple_args;
    tuple_args.set_real("x", 1.5);
    tuple_args.set_real("p.1", 4.0);
    tuple_args.set_int("p.2", 3);
    tupled.set_execution_report(true);
    {
      stanli_test::StdoutCapture diagnostic(stderr);
      const std::vector<DataMap::Entry> leaves = tupled.results(tuple_args);
      const auto report = diagnostic.finish();
      check(leaves.size() == 2 && leaves[0].r == std::vector<double>{6.0} &&
                leaves[0].dims.empty() &&
                leaves[1].r == std::vector<double>({1.5, 1.5, 1.5}) &&
                leaves[1].dims == std::vector<int64_t>{3} &&
                report.find("\"value_engine\":\"stanlir\"") !=
                    std::string::npos &&
                report.find("\"interpreter_events\":[]") != std::string::npos,
            "a tuple function returns each leaf on StanLIR");
    }
    {
      DataMap empty_tuple_args = tuple_args;
      empty_tuple_args.set_int("p.2", 0);
      const std::vector<DataMap::Entry> leaves =
          tupled.results(empty_tuple_args);
      check(leaves.size() == 2 && leaves[0].r == std::vector<double>{6.0} &&
                leaves[0].dims.empty() && leaves[1].r.empty() &&
                leaves[1].dims == std::vector<int64_t>{0},
            "a tuple function preserves zero-length leaves");
    }
    throws_with([&] { tupled(tuple_args); }, "returns a tuple",
                "a tuple function refuses a single-result call");

    Function affine(source, "affine");
    DataMap args;
    args.set_real_array("x", {1.0, 2.0, 4.0});
    args.set_real("a", 2.5);
    args.set_real("b", -1.0);
    const DataMap::Entry result = compiled_call(affine, args);
    check(!result.is_int, "vector result is real");
    check(result.dims == std::vector<int64_t>{3},
          "vector result keeps dimensions");
    check(result.r == std::vector<double>({1.5, 4.0, 9.0}),
          "vector result values");

    // A cache hit must read the current real values, including when the caller
    // supplied an integer that was promoted to a real formal.
    args.set_real("a", -2.0);
    check(compiled_call(affine, args).r == std::vector<double>({-3, -5, -9}),
          "cached program does not fold real argument values");
    Function exits(source, "branch_exit");
    for (double x : {2., -3., -1.5, -.5}) {
      DataMap input;
      input.set_real("x", x);
      const double want = x > 0    ? 2 * x
                          : x < -2 ? -3 * x
                          : x < -1 ? -4 * x
                                   : x + 7;
      check(compiled_call(exits, input).r == std::vector<double>{want},
            "standalone compiled early exits");
    }
    Function sized(source, "sized");
    for (int n : {0, 3, 1, 3, 8, 2, 4, 5, 6, 7, 9, 0}) {
      DataMap input;
      input.set_real("x", .5);
      input.set_int("n", n);
      (void)sized(
          input);  // A missing signature promotes after cache saturation.
      const auto got = compiled_call(sized, input);
      std::vector<double> want;
      for (int i = 1; i <= n; ++i) want.push_back(.5 + i);
      check(got.r == want && got.dims == std::vector<int64_t>{n},
            "specialization follows every integer value and zero extent");
    }
    // Isolated signatures after saturation compile ephemerally without
    // evicting cached plans; a repeated new signature then promotes into cache.
    for (int n : {20, 21}) {
      DataMap input;
      input.set_real("x", .5);
      input.set_int("n", n);
      stanli_test::StdoutCapture diagnostic(stderr);
      const auto got = sized(input);
      const auto report = diagnostic.finish();
      check(
          got.r.size() == (size_t)n &&
              report.find("\"value_engine\":\"stanlir\"") !=
                  std::string::npos &&
              report.find("\"interpreter_events\":[]") != std::string::npos &&
              report.find("awaiting a repeated signature") != std::string::npos,
          "one-off signatures avoid cache eviction after cache saturation");
    }
    {
      DataMap input;
      input.set_real("x", .5);
      input.set_int("n", 21);
      check(compiled_call(sized, input).r.size() == 21,
            "stable new signature promotes after a second miss");
    }
    Function array_identity(source, "array_identity");
    DataMap array_arg;
    array_arg.set_real_array("x", {1, 2, 3});
    check(compiled_call(array_identity, array_arg).r ==
              std::vector<double>({1, 2, 3}),
          "scalar arrays preserve public storage");
    Function nested(source, "nested_identity");
    DataMap nested_arg;
    nested_arg.set_real_array("x", {1, 2, 3, 4, 5, 6}, {2, 3});
    {
      const auto got = compiled_call(nested, nested_arg);
      check(got.r == std::vector<double>({1, 2, 3, 4, 5, 6}) &&
                got.dims == std::vector<int64_t>({2, 3}),
            "array-of-vector storage preserves public order");
    }
    for (const char* name :
         {"nested_scalars", "nested_rows", "nested_matrices"}) {
      Function transform(source, name);
      const bool matrices = std::string(name) == "nested_matrices";
      for (int outer : {1, 2, 3}) {
        const std::vector<int64_t> dims =
            matrices ? std::vector<int64_t>{outer, 2, 3}
                     : std::vector<int64_t>{outer, 3};
        const size_t width = outer * (matrices ? 6 : 3);
        for (double scale : {2.0, -0.5}) {
          std::vector<double> input(width), expected(width);
          for (size_t k = 0; k < width; ++k) {
            input[k] = k + scale;
            const size_t i = k % outer + 1;
            const size_t row = (k / outer) % 2 + 1;
            const size_t col = k / (outer * 2) + 1;
            expected[k] = scale * input[k] + 100 * i +
                          (matrices ? 10 * row + col : k / outer + 1);
          }
          DataMap args;
          args.set_real_array("x", input, dims);
          args.set_real("a", scale);
          const auto got = compiled_call(transform, args);
          check(got.r == expected && got.dims == dims && !got.is_int,
                "nested indexed arithmetic preserves serialized order and "
                "current values");
        }
      }
    }
    Function nested_ints(source, "nested_integers");
    Function matrix_identity(source, "nested_matrix_identity");
    // Empty outer arrays and zero-width leaves preserve all trailing extents.
    for (const auto& dims :
         {std::vector<int64_t>{2, 3}, {0, 3}, {2, 0}, {1, 1}}) {
      DataMap args;
      std::vector<int> ints(static_cast<size_t>(dims[0] * dims[1]));
      for (size_t k = 0; k < ints.size(); ++k) ints[k] = int(k) * 3 - 4;
      args.set_int_array("x", ints, dims);
      auto got = compiled_call(nested_ints, args);
      check(got.is_int && got.i == ints && got.dims == dims,
            "nested integer specialization preserves order, shape and mirrors");
      std::vector<double> reals(ints.begin(), ints.end());
      args.set_real_array("x", reals, dims);
      got = compiled_call(nested, args);
      check(got.r == reals && got.dims == dims,
            "array-of-vector empty and singleton extents");
    }
    for (const auto& dims : {std::vector<int64_t>{2, 3, 2, 3},
                             {0, 3, 2, 3},
                             {2, 0, 2, 3},
                             {2, 3, 0, 3},
                             {2, 3, 2, 0}}) {
      size_t n = 1;
      for (auto d : dims) n *= d;
      std::vector<double> input(n);
      for (size_t k = 0; k < n; ++k) input[k] = double(k) - 7.5;
      DataMap args;
      args.set_real_array("x", input, dims);
      const auto got = compiled_call(matrix_identity, args);
      check(got.r == input && got.dims == dims,
            "nested arrays of matrices preserve complete geometry");
    }
    {
      std::vector<double> input(65536);
      for (size_t i = 0; i < input.size(); ++i) input[i] = double(i) - 1024;
      for (int repeat = 0; repeat < 2; ++repeat) {
        input[17] = repeat + 0.25;
        DataMap args;
        args.set_real_array("x", input, {8192, 8});
        const auto got = compiled_call(nested, args);
        check(got.r == input && got.dims == std::vector<int64_t>({8192, 8}),
              "large no-op function reads current input without a layout "
              "roundtrip");
      }
    }
    Function nested_length(source, "nested_length");
    for (double gate : {1.0, -1.0, 2.0}) {
      DataMap args;
      args.set_real_array("x", {1, 2, 3, 4, 5, 6}, {2, 3});
      args.set_real("gate", gate);
      if (gate > 0) {
        check(compiled_call(nested_length, args).i == std::vector<int>{3},
              "runtime prefix preserves the fixed leaf length");
      } else {
        throws_with([&] { (void)compiled_call(nested_length, args); }, "index",
                    "shape query retains runtime bounds errors");
      }
    }
    {
      Function empty_read(source, "nested_scalars");
      DataMap args;
      args.set_real_array("x", {}, {0, 3});
      args.set_real("a", 2.0);
      throws_with([&] { (void)empty_read(args); }, "index",
                  "constant prefix cannot erase an empty-array read");
    }
    Function dynamic(source, "dynamic_result");
    dynamic.set_execution_report(true);
    for (double x : {1., -1., 2.}) {
      DataMap input;
      input.set_real("x", x);
      stanli_test::StdoutCapture diagnostic(stderr);
      const auto got = dynamic(input);
      const auto report = diagnostic.finish();
      const int n = x > 0 ? 2 : 3;
      check(got.r == std::vector<double>(n, x) &&
                got.dims == std::vector<int64_t>{n} &&
                report.find("\"value_engine\":\"stanlir\"") !=
                    std::string::npos &&
                report.find("\"interpreter_events\":[]") != std::string::npos &&
                report.find("\"event\":") == std::string::npos,
            "shape-changing returns run via concrete StanLIR specialization");
    }
    {
      Function dynamic_print(
          "functions {\n"
          "  vector dyn_p(real x) {\n"
          "    print(\"dyn:\", x);\n"
          "    if (x > 0) return rep_vector(x, 2);\n"
          "    return rep_vector(x, 3);\n"
          "  }\n"
          "}\n",
          "dyn_p");
      for (double x : {1., -1.}) {
        DataMap input;
        input.set_real("x", x);
        stanli_test::StdoutCapture capture;
        const auto got = compiled_call(dynamic_print, input);
        const int n = x > 0 ? 2 : 3;
        check(got.r == std::vector<double>(n, x) &&
                  capture.finish() == "dyn:" + std::to_string((int)x) + "\n",
              "concrete specialization executes print exactly once");
      }
    }
    Function observed(source, "observed");
    for (double x : {1., -1., 2.}) {
      DataMap input;
      input.set_real("x", x);
      stanli_test::StdoutCapture capture;
      if (x < 0)
        throws_with([&] { (void)compiled_call(observed, input); }, "bad:-1",
                    "compiled rejection preserves message");
      else
        check(compiled_call(observed, input).r == std::vector<double>{x + 1},
              "compiled effects recover after rejection");
      check(capture.finish() == "seen:" + std::to_string((int)x) + "\n",
            "print executes exactly once, including first call and failure");
    }
    Function guarded(source, "guarded_constructor");
    for (double x : {-1., 1., -2.}) {
      DataMap input;
      input.set_real("x", x);
      input.set_int("n", -1);
      stanli_test::StdoutCapture capture;
      if (x > 0)
        throws_with([&] { (void)guarded(input); }, "linspaced_vector",
                    "constructor error occurs only on the executed branch");
      else
        check(compiled_call(guarded, input).r == std::vector<double>{x},
              "compile-time constructor errors defer without rejecting an "
              "untaken branch");
      check(capture.finish() == "checked:" + std::to_string((int)x) + "\n",
            "deferred constructor compilation preserves exactly one print");
    }
    Function rng(source, "unseeded_rng");
    throws_with([&] { (void)rng(DataMap{}); }, "normal_rng",
                "unseeded standalone RNG keeps its existing error");

    // Concurrent calls can compile/evict plans while another call uses them.
    // Execution buffers are per call; admission is observed separately above.
    std::atomic<bool> concurrent_ok{true};
    std::vector<std::thread> workers;
    for (int worker = 0; worker < 4; ++worker)
      workers.emplace_back([&, worker] {
        try {
          for (int repeat = 0; repeat < 30; ++repeat) {
            DataMap input;
            const int n = (repeat + worker) % 12;
            input.set_real("x", worker + .25);
            input.set_int("n", n);
            const auto got = sized(input);
            if (got.r.size() != (size_t)n ||
                got.dims != std::vector<int64_t>{n})
              concurrent_ok = false;
            for (int i = 0; i < n; ++i)
              if (got.r[i] != worker + .25 + i + 1) concurrent_ok = false;
          }
        } catch (...) {
          concurrent_ok = false;
        }
      });
    for (auto& worker : workers) worker.join();
    check(concurrent_ok,
          "concurrent specialization and eviction preserve calls");

    Function plus_one(source, "plus_one");
    DataMap ints;
    ints.set_int("x", 41);
    const DataMap::Entry integer = compiled_call(plus_one, ints);
    check(integer.is_int && integer.i == std::vector<int>({42}) &&
              integer.r == std::vector<double>({42.0}) && integer.dims.empty(),
          "integer result keeps both representations");

    ints.set_int("x", std::numeric_limits<int>::max() - 1);
    const auto boundary = plus_one(ints);
    check(boundary.i == std::vector<int>{std::numeric_limits<int>::max()} &&
              boundary.r ==
                  std::vector<double>{(double)std::numeric_limits<int>::max()},
          "integer fallback retains result mirrors at the 32-bit boundary");
    ints.set_int("x", 41);
    for (const char* name : {"integer_divide", "integer_modulo"}) {
      Function operation(source, name);
      DataMap input;
      input.set_int("x", -7);
      input.set_int("y", 3);
      const auto got = compiled_call(operation, input);
      const int want = std::string(name) == "integer_divide" ? -2 : -1;
      check(got.i == std::vector<int>{want} &&
                got.r == std::vector<double>{(double)want},
            "integer fallback preserves negative division and remainder");
    }
    Function noop(source, "noop");
    const auto empty_result = compiled_call(noop, DataMap{});
    check(empty_result.r.empty() && empty_result.i.empty() &&
              empty_result.dims.empty(),
          "void function compiles on StanLIR and preserves empty writer call");

    Function real_identity(source, "real_identity");
    const DataMap::Entry promoted_real = compiled_call(real_identity, ints);
    check(!promoted_real.is_int && promoted_real.i.empty() &&
              promoted_real.r == std::vector<double>({41.0}),
          "integer argument is promoted to the real formal");

    Function scale(source, "scale_matrix");
    DataMap matrix;
    // Matrix storage is column-major: [1 3; 2 4].
    matrix.set_real_array("x", {1.0, 2.0, 3.0, 4.0}, {2, 2});
    matrix.set_real("a", 3.0);
    const DataMap::Entry scaled = compiled_call(scale, matrix);
    check(scaled.dims == std::vector<int64_t>({2, 2}),
          "matrix result keeps dimensions");
    check(scaled.r == std::vector<double>({3.0, 6.0, 9.0, 12.0}),
          "matrix result keeps column-major values");

    for (const auto& dims :
         std::vector<std::vector<int64_t>>{{0, 3}, {3, 0}, {0, 0}}) {
      matrix.set_real_array("x", {}, dims);
      const auto empty = compiled_call(scale, matrix);
      check(empty.r.empty() && empty.dims == dims,
            "zero matrices key and preserve full logical extents");
    }
    Function overloaded(source, "overloaded");
    DataMap scalar;
    scalar.set_real("x", 2.0);
    check(overloaded(scalar).r == std::vector<double>({2.5}),
          "overload selected by scalar rank");
    DataMap vector;
    vector.set_real_array("x", {1.0, 2.0, 3.0});
    check(overloaded(vector).r == std::vector<double>({6.0}),
          "overload selected by vector rank");

    Function numeric(source, "numeric");
    if (std::numeric_limits<long>::max() > std::numeric_limits<int>::max()) {
      const long wide = (long)((int64_t)std::numeric_limits<int>::max() + 1);
      DataMap input;
      input.set_int("x", wide);
      stanli_test::StdoutCapture diagnostic(stderr);
      Function promote_integer(source, "promote_integer");
      promote_integer.set_execution_report(true);
      const auto got = promote_integer(input);
      const auto report = diagnostic.finish();
      check(!got.is_int && got.i.empty() &&
                got.r == std::vector<double>{1.5 * (double)wide} &&
                report.find("\"value_engine\":\"stanlir\"") !=
                    std::string::npos &&
                report.find("\"interpreter_events\":[]") != std::string::npos &&
                report.find("\"event\":") == std::string::npos &&
                report.find("integer input mirrors") != std::string::npos,
            "noncanonical integer mirrors preserve the legacy C++ API result");
      input.set_int("x", (int)wide);
      check(compiled_call(promote_integer, input).r ==
                std::vector<double>{1.5 * (double)(int)wide},
            "canonical and noncanonical integer mirrors cannot share a "
            "compiled plan");
    }

    DataMap promoted;
    promoted.set_int("x", 2);
    Function promoted_return(source, "promoted_return");
    const auto promoted_result = promoted_return(promoted);
    check(!promoted_result.is_int && promoted_result.i.empty() &&
              promoted_result.r == std::vector<double>{12},
          "a typed real return clears interpreter integer mirrors too");
    check(numeric(promoted).r == std::vector<double>({12.0}),
          "integer overload wins over real promotion");
    for (int i = 0; i < 3; ++i) {
      check(numeric(scalar).r == std::vector<double>({22.0}),
            "cached candidates select a real overload after an integer");
      check(numeric(promoted).r == std::vector<double>({12.0}),
            "cached candidates select an integer overload after a real");
      throws_with([&] { (void)numeric(vector); }, "no overload",
                  "cached candidates still reject invalid ranks");
      check(overloaded(vector).r == std::vector<double>({6.0}) &&
                overloaded(scalar).r == std::vector<double>({2.5}),
            "cached candidates select by the current rank");
    }
    throws_with([&] { (void)numeric(vector); }, "has rank 1, expected 0",
                "an unmatched call says why each overload was refused");
    Function resolved(source, "numeric(real)");
    check(resolved(promoted).r == std::vector<double>({22.0}),
          "resolved signature preserves promotion despite integer overload");
    Function direction(source, "direction");
    throws_with([&] { (void)direction(vector); }, "ambiguously match",
                "cached candidates preserve vector/row-vector ambiguity");
    Function resolved_direction(source, "direction(vector)");
    check(resolved_direction(vector).r == std::vector<double>({6.0}),
          "resolved signature disambiguates identical host ranks");

    // Recursive calls cannot be inlined away: they exercise the cached full
    // definition table, not just the top-level candidate list.
    Function descend(source, "descend");
    DataMap recursive;
    recursive.set_real("x", 1.5);
    recursive.set_int("remaining", 3);
    check(descend(recursive).r == std::vector<double>({4.5}),
          "cached table supports nested user-function calls");
    recursive.set_int("remaining", 70);
    check(descend(recursive).r == std::vector<double>({71.5}),
          "cached table runs deep recursion iteratively via CallUdf");
    recursive.set_int("remaining", 100001);
    throws_with([&] { (void)descend(recursive); },
                "recursive UDF depth limit exceeded",
                "cached table preserves recursion depth guard");
    recursive.set_int("remaining", 2);
    check(descend(recursive).r == std::vector<double>({3.5}),
          "cached table recovers after an interpreter failure");

    throws_with(
        [&] {
          DataMap missing;
          missing.set_real("a", 1.0);
          missing.set_real("b", 2.0);
          (void)affine(missing);
        },
        "variable not provided: x", "missing named argument reports its name");

    throws_with(
        [&] {
          DataMap wrong;
          wrong.set_real("x", 1.0);
          wrong.set_real("a", 1.0);
          wrong.set_real("b", 2.0);
          (void)affine(wrong);
        },
        "rank 0, expected 1", "argument rank mismatch is rejected");

    throws_with([&] { Function absent(source, "absent"); },
                "Stan function not found", "missing function is rejected");

    const DataMap::Entry one_shot =
        stanli::evaluate_function(source, "plus_one", ints);
    check(one_shot.i == std::vector<int>({42}),
          "one-shot evaluate_function entry point");

    // Conditional resizing of a zero-length local inside a tuple-returning
    // standalone function triggers AdoptShape + concrete specialization rather
    // than leaking an uncaught internal exception.
    {
      Function adopt_tuple(
          "functions {\n"
          "  tuple(real, real) f(real x) {\n"
          "    vector[0] v;\n"
          "    if (x > 0) v = rep_vector(1, 2);\n"
          "    return (sum(v), x);\n"
          "  }\n"
          "}\n",
          "f");
      DataMap pos_arg;
      pos_arg.set_real("x", 1.0);
      const std::vector<DataMap::Entry> pos = adopt_tuple.results(pos_arg);
      check(pos.size() == 2 && pos[0].r == std::vector<double>{2.0} &&
                pos[1].r == std::vector<double>{1.0},
            "AdoptShape tuple function f(1.0) returns (2, 1)");
      DataMap neg_arg;
      neg_arg.set_real("x", -1.0);
      const std::vector<DataMap::Entry> neg = adopt_tuple.results(neg_arg);
      check(neg.size() == 2 && neg[0].r == std::vector<double>{0.0} &&
                neg[1].r == std::vector<double>{-1.0},
            "AdoptShape tuple function f(-1.0) returns (0, -1)");
    }

    // Preceding print statements flush before a deferred builtin size check
    // throws at runtime.
    {
      Function print_before_size_err(
          "functions {\n"
          "  real f(real x) {\n"
          "    print(\"BEFORE\");\n"
          "    return dot_product(rep_vector(x, 1), rep_vector(1, 2));\n"
          "  }\n"
          "}\n",
          "f");
      DataMap arg;
      arg.set_real("x", 3.0);
      stanli_test::StdoutCapture capture;
      throws_with([&] { (void)print_before_size_err(arg); },
                  "must match in size",
                  "dot_product size mismatch throws at runtime");
      const std::string printed = capture.finish();
      check(printed.find("BEFORE") != std::string::npos,
            "preceding print executes before dot_product size error");
    }

    // Concrete extent expressions inside user functions (sum, non-folding
    // reductions like mean, local variables, and preceding prints).
    {
      const std::string extent_src =
          "functions {\n"
          "  vector rep_sum(data vector x) {\n"
          "    return rep_vector(1, to_int(sum(x)));\n"
          "  }\n"
          "  vector rep_mean_print(data vector x) {\n"
          "    print(\"BEFORE_MEAN\");\n"
          "    vector[to_int(mean(x) * 2)] out = rep_vector(2, to_int(mean(x) "
          "* "
          "2));\n"
          "    return out;\n"
          "  }\n"
          "  vector rep_local_sum(data vector x) {\n"
          "    int s = to_int(sum(x));\n"
          "    return rep_vector(3, s);\n"
          "  }\n"
          "}\n";
      DataMap vec_arg;
      vec_arg.set_real_array("x", {2.0, 3.0});
      Function rep_sum(extent_src, "rep_sum");
      const DataMap::Entry sum_res = rep_sum(vec_arg);
      check(sum_res.r == std::vector<double>({1.0, 1.0, 1.0, 1.0, 1.0}) &&
                sum_res.dims == std::vector<int64_t>{5},
            "standalone UDF rep_vector(1, to_int(sum(x))) evaluates concrete "
            "extent");
      Function rep_mean_print(extent_src, "rep_mean_print");
      {
        stanli_test::StdoutCapture capture;
        const DataMap::Entry mean_res = rep_mean_print(vec_arg);
        const std::string printed = capture.finish();
        check(mean_res.r == std::vector<double>({2.0, 2.0, 2.0, 2.0, 2.0}) &&
                  mean_res.dims == std::vector<int64_t>{5},
              "standalone UDF non-folding mean extent evaluates concrete "
              "extent");
        check(printed == "BEFORE_MEAN\n",
              "standalone UDF concrete extent preserves preceding print once");
      }
      Function rep_local_sum(extent_src, "rep_local_sum");
      const DataMap::Entry local_res = rep_local_sum(vec_arg);
      check(local_res.r == std::vector<double>({3.0, 3.0, 3.0, 3.0, 3.0}) &&
                local_res.dims == std::vector<int64_t>{5},
            "standalone UDF local sum(x) folds into extent");
    }

    // Standalone functions may invoke ODE and algebraic solvers directly.
    {
      Function solver_fn(
          "functions {\n"
          "  vector rhs(real t, vector y, real k) { return -k * y; }\n"
          "  vector sys(vector x, real k) { return [x[1] * x[1] - k]'; }\n"
          "  real both(real k) {\n"
          "    array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {1.0}, k);\n"
          "    vector[1] x = solve_newton(sys, [1.0]', k);\n"
          "    return ys[1][1] + x[1];\n"
          "  }\n"
          "}\n",
          "both");
      DataMap arg;
      arg.set_real("k", 0.4);
      const DataMap::Entry out = solver_fn(arg);
      const double want = std::exp(-0.4) + std::sqrt(0.4);
      check(
          !out.is_int && out.r.size() == 1 && std::fabs(out.r[0] - want) < 1e-6,
          "standalone function calls ode_rk45 and solve_newton");

      Function nested_fn(
          "functions {\n"
          "  vector rhs(real t, vector y, real x) { return -x * y; }\n"
          "  vector sys(vector x, real target_y) {\n"
          "    array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {1.0}, "
          "x[1]);\n"
          "    return [ys[1][1] - target_y]';\n"
          "  }\n"
          "  real solve_rate(real target_y) {\n"
          "    return solve_newton(sys, [0.5]', target_y)[1];\n"
          "  }\n"
          "}\n",
          "solve_rate");
      DataMap target_arg;
      target_arg.set_real("target_y", 0.5);
      const DataMap::Entry root = nested_fn(target_arg);
      check(!root.is_int && root.r.size() == 1 &&
                std::fabs(root.r[0] - std::log(2.0)) < 1e-5,
            "standalone solve_newton callback calls ode_rk45 with Jacobian");
    }

    // Complex arguments and results are desugared to (.real, .imag) leaves.
    {
      Function cx_scalar(
          "functions {\n"
          "  complex cx_mul(complex a, complex b) { return a * b; }\n"
          "}\n",
          "cx_mul");
      DataMap args;
      args.set_real("a.real", 2.0);
      args.set_real("a.imag", 3.0);
      args.set_real("b.real", 4.0);
      args.set_real("b.imag", -5.0);
      // (2 + 3i) * (4 - 5i) = (8 + 15) + (-10 + 12)i = 23 + 2i
      const std::vector<DataMap::Entry> out = cx_scalar.results(args);
      check(out.size() == 2 && !out[0].is_int && !out[1].is_int &&
                out[0].r.size() == 1 && out[1].r.size() == 1 &&
                std::fabs(out[0].r[0] - 23.0) < 1e-12 &&
                std::fabs(out[1].r[0] - 2.0) < 1e-12,
            "standalone complex scalar multiply");

      Function cx_vec(
          "functions {\n"
          "  complex_vector cx_exp_vec(complex_vector z) {\n"
          "    complex_vector[num_elements(z)] out;\n"
          "    for (i in 1:num_elements(z)) out[i] = exp(z[i]);\n"
          "    return out;\n"
          "  }\n"
          "}\n",
          "cx_exp_vec");
      DataMap vargs;
      DataMap::Entry vre;
      vre.is_int = false;
      vre.dims = {2};
      vre.r = {0.0, 1.0};
      DataMap::Entry vim;
      vim.is_int = false;
      vim.dims = {2};
      vim.r = {0.5, -0.25};
      vargs.set("z.real", vre);
      vargs.set("z.imag", vim);
      const std::vector<DataMap::Entry> vout = cx_vec.results(vargs);
      check(
          vout.size() == 2 && vout[0].dims == std::vector<int64_t>{2} &&
              vout[1].dims == std::vector<int64_t>{2} &&
              std::fabs(vout[0].r[0] - std::cos(0.5)) < 1e-12 &&
              std::fabs(vout[1].r[0] - std::sin(0.5)) < 1e-12 &&
              std::fabs(vout[0].r[1] - std::exp(1.0) * std::cos(-0.25)) <
                  1e-12 &&
              std::fabs(vout[1].r[1] - std::exp(1.0) * std::sin(-0.25)) < 1e-12,
          "standalone complex vector exp");

      Function cx_mat(
          "functions {\n"
          "  complex_matrix cx_scale(complex_matrix M, complex s) {\n"
          "    return s * M;\n"
          "  }\n"
          "}\n",
          "cx_scale");
      DataMap margs;
      DataMap::Entry mre;
      mre.is_int = false;
      mre.dims = {2, 2};
      mre.r = {1.0, 2.0, 3.0, 4.0};
      DataMap::Entry mim;
      mim.is_int = false;
      mim.dims = {2, 2};
      mim.r = {0.5, -1.0, 0.0, 2.0};
      margs.set("M.real", mre);
      margs.set("M.imag", mim);
      margs.set_real("s.real", 0.0);
      margs.set_real("s.imag", 1.0);
      // i * (re + i*im) = -im + i*re
      const std::vector<DataMap::Entry> mout = cx_mat.results(margs);
      check(mout.size() == 2 && mout[0].dims == (std::vector<int64_t>{2, 2}) &&
                mout[1].dims == (std::vector<int64_t>{2, 2}) &&
                std::fabs(mout[0].r[0] - (-0.5)) < 1e-12 &&
                std::fabs(mout[1].r[0] - 1.0) < 1e-12 &&
                std::fabs(mout[0].r[3] - (-2.0)) < 1e-12 &&
                std::fabs(mout[1].r[3] - 4.0) < 1e-12,
            "standalone complex matrix scale");

      Function cx_tuple(
          "functions {\n"
          "  tuple(complex, real) cx_pair(complex z) {\n"
          "    return (conj(z), abs(z));\n"
          "  }\n"
          "}\n",
          "cx_pair");
      DataMap targs;
      targs.set_real("z.real", 3.0);
      targs.set_real("z.imag", 4.0);
      const std::vector<DataMap::Entry> tout = cx_tuple.results(targs);
      check(tout.size() == 3 && std::fabs(tout[0].r[0] - 3.0) < 1e-12 &&
                std::fabs(tout[1].r[0] - (-4.0)) < 1e-12 &&
                std::fabs(tout[2].r[0] - 5.0) < 1e-12,
            "standalone complex tuple return");

      // Public pre-desugaring signature lookup: f(complex) works while
      // f(real,real) must fail when only f(complex) and f(real) are defined.
      const char* cx_sig_src =
          "functions {\n"
          "  complex cx_id(complex z) { return z; }\n"
          "  real cx_id(real x) { return x; }\n"
          "}\n";
      Function cx_by_sig(cx_sig_src, "cx_id(complex)");
      const std::vector<DataMap::Entry> sig_out = cx_by_sig.results(targs);
      check(sig_out.size() == 2 && std::fabs(sig_out[0].r[0] - 3.0) < 1e-12 &&
                std::fabs(sig_out[1].r[0] - 4.0) < 1e-12,
            "standalone complex resolved signature lookup");
      throws_with([&] { Function bad_sig(cx_sig_src, "cx_id(real,real)"); },
                  "not found",
                  "standalone complex rejects desugared real,real signature");

      // Mismatched complex half dimensions must be rejected.
      DataMap bad_dims;
      DataMap::Entry bre, bim;
      bre.dims = {1};
      bre.r = {1.0};
      bim.dims = {2};
      bim.r = {1.0, 2.0};
      bad_dims.set("z.real", bre);
      bad_dims.set("z.imag", bim);
      throws_with([&] { (void)cx_vec.results(bad_dims); },
                  "matching dimensions",
                  "standalone complex rejects mismatched half dimensions");

      // Unexpected extra named argument must be rejected.
      DataMap extra_args = targs;
      extra_args.set_real("bogus_extra", 9.0);
      throws_with([&] { (void)cx_by_sig.results(extra_args); },
                  "unexpected argument",
                  "standalone explicit signature rejects extra argument");
      throws_with([&] { (void)cx_tuple.results(extra_args); },
                  "unexpected argument",
                  "standalone overload selection rejects extra argument");

      // Dynamic CSR structural validation: use a real-controlled branch so u/v
      // are genuinely runtime-unknown (hitting the kDyn CSR path) and verify
      // malformed u/v/b are rejected at runtime.
      Function dyn_csr(
          "functions {\n"
          "  vector dyn_mv(int m, int n, vector w, array[] int v, array[] int "
          "u,\n"
          "                vector b, real flag, int bad_u0, int bad_col) {\n"
          "    array[size(u)] int u2 = u;\n"
          "    array[size(v)] int v2 = v;\n"
          "    if (flag > 0.0) {\n"
          "      u2[1] = bad_u0;\n"
          "      if (size(v2) > 0) v2[1] = bad_col;\n"
          "    }\n"
          "    return csr_matrix_times_vector(m, n, w, v2, u2, b);\n"
          "  }\n"
          "}\n",
          "dyn_mv");
      auto make_csr_args = [](int m, int n, std::vector<double> w,
                              std::vector<int> v, std::vector<int> u,
                              std::vector<double> b, int u0, int col) {
        DataMap a;
        a.set_int("m", m);
        a.set_int("n", n);
        a.set_real_array("w", std::move(w));
        a.set_int_array("v", std::move(v));
        a.set_int_array("u", std::move(u));
        a.set_real_array("b", std::move(b));
        a.set_real("flag", 1.0);
        a.set_int("bad_u0", u0);
        a.set_int("bad_col", col);
        return a;
      };
      throws_with(
          [&] {
            (void)dyn_csr.results(
                make_csr_args(1, 1, {3.0}, {1}, {2, 2}, {1.0}, 2, 1));
          },
          "u does not describe", "dynamic CSR rejects u[0] != 1");
      throws_with(
          [&] {
            (void)dyn_csr.results(
                make_csr_args(1, 1, {3.0}, {1}, {1, 2}, {1.0}, 1, 2));
          },
          "out of range", "dynamic CSR rejects v[k] > n");
      throws_with(
          [&] {
            (void)dyn_csr.results(
                make_csr_args(1, 2, {3.0}, {1}, {1, 2}, {1.0}, 1, 1));
          },
          "must match in size", "dynamic CSR rejects size(b) != n");
      throws_with(
          [&] {
            (void)dyn_csr.results(
                make_csr_args(2, 2, {3.0}, {1}, {1, 3, 2}, {1.0, 2.0}, 1, 1));
          },
          "not monotone", "dynamic CSR rejects non-monotone u");
    }
  } catch (const std::exception& e) {
    std::printf("FAIL unexpected exception: %s\n", e.what());
    ++failures;
  }

  return finish("test_function");
}
