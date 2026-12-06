#include <stanli/graph.hpp>
#include <stanli/optable.hpp>
#include <stanli/structured_loop.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

static int failures = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

static void fixed_scalar_index_tests() {
  const Kernel& kernel = *find_kernel(OP_INDEX_DYNAMIC);
  for (int mutation = 0; mutation < 5; ++mutation) {
    for (double at : {-1.0, 0.0, 1.0, 2.0, 4.0, 4.5, 5.0,
                      std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()}) {
      DynamicIndexSpec spec;
      spec.axes = {{DynamicIndexSpec::Axis::Single, 4, 1, 1, 0}};
      spec.selected_size = 1;
      if (mutation == 1) spec.axes[0].stride = 2;
      if (mutation == 2) spec.axes[0].input_offset = 1;
      if (mutation == 3) spec.axes[0].extent = 3;
      if (mutation == 4) spec.selected_size = 2;
      double base[] = {0.2, -0.4, 1.7, 3.1};
      double seed = -2.75;
      double outputs[2] = {};
      double adjoints[2][4] = {};
      std::string errors[2];
      for (int path = 0; path < 2; ++path) {
        // An extra input forces the general descriptor path but has no
        // numerical role. The selector, shape and error obligations agree.
        spec.input_count = path ? 3 : 2;
        KernelCtx c{};
        c.n_in = spec.input_count;
        c.in[0] = {base, 4};
        c.in[1] = {&at, 1};
        c.in[2] = {&at, 1};
        c.in_adj[0] = {adjoints[path], 4};
        c.out = {outputs + path, 1};
        c.out_adj_vec = {&seed, 1};
        c.udata = &spec;
        try {
          kernel.forward(c);
          kernel.backward(c);
        } catch (const std::out_of_range& error) {
          errors[path] = std::string("range:") + error.what();
        } catch (const std::logic_error& error) {
          errors[path] = std::string("logic:") + error.what();
        }
      }
      check(errors[0] == errors[1], "scalar index preserves validation errors");
      check(outputs[0] == outputs[1], "scalar index preserves values");
      check(std::memcmp(adjoints[0], adjoints[1], sizeof(adjoints[0])) == 0,
            "scalar index preserves adjoints");
    }
  }
}

// A matrix row, a matrix column and a row of an array of vectors read a
// strided run of cells. The run's own path and the general path agree on
// values, adjoints and errors, also for descriptors the run does not accept.
static void strided_run_index_tests() {
  using Axis = DynamicIndexSpec::Axis;
  const Kernel& kernel = *find_kernel(OP_INDEX_DYNAMIC);
  struct Shape {
    const char* name;
    bool matrix_leaf;
    Axis first, second;
    int64_t selected;
    int expect[2];  // the first two cells selected by index 2
  };
  const Shape shapes[] = {
      {"matrix row",
       true,
       {Axis::Single, 3, 1, 1, 0},
       {Axis::All, 2, 3, 2, 0},
       2,
       {1, 4}},
      {"matrix column",
       true,
       {Axis::All, 3, 1, 3, 0},
       {Axis::Single, 2, 3, 1, 0},
       3,
       {3, 4}},
      {"array row",
       false,
       {Axis::Single, 3, 2, 1, 0},
       {Axis::All, 2, 1, 2, 0},
       2,
       {2, 3}},
  };
  for (const Shape& shape : shapes) {
    for (int mutation = 0; mutation < 5; ++mutation) {
      for (double at : {-1.0, 0.0, 1.0, 2.0, 3.0, 3.5,
                        std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
        DynamicIndexSpec spec;
        spec.matrix_leaf = shape.matrix_leaf;
        spec.axes = {shape.first, shape.second};
        spec.selected_size = shape.selected;
        Axis& single = spec.axes[spec.axes[0].kind == Axis::Single ? 0 : 1];
        if (mutation == 1) spec.axes[spec.matrix_leaf ? 0 : 1].stride = 2;
        if (mutation == 2) single.input_offset = 1;
        if (mutation == 3) single.extent = 2;
        if (mutation == 4) spec.selected_size += 1;
        double base[] = {0.2, -0.4, 1.7, 3.1, -5.3, 0.9};
        double seed[] = {-2.75, 1.5, 0.125, 4.0};
        double outputs[2][4] = {};
        double adjoints[2][6] = {};
        std::string errors[2];
        for (int path = 0; path < 2; ++path) {
          spec.input_count = path ? 3 : 2;
          KernelCtx c{};
          c.n_in = spec.input_count;
          c.in[0] = {base, 6};
          c.in[1] = {&at, 1};
          c.in[2] = {&at, 1};
          c.in_adj[0] = {adjoints[path], 6};
          c.out = {outputs[path], shape.selected};
          c.out_adj_vec = {seed, shape.selected};
          c.udata = &spec;
          try {
            kernel.forward(c);
            kernel.backward(c);
          } catch (const std::out_of_range& error) {
            errors[path] = std::string("range:") + error.what();
          } catch (const std::logic_error& error) {
            errors[path] = std::string("logic:") + error.what();
          }
        }
        const std::string what = std::string(shape.name) + " mutation " +
                                 std::to_string(mutation) + " at " +
                                 std::to_string(at);
        check(errors[0] == errors[1], what + ": same validation errors");
        check(std::memcmp(outputs[0], outputs[1], sizeof(outputs[0])) == 0,
              what + ": same values");
        check(std::memcmp(adjoints[0], adjoints[1], sizeof(adjoints[0])) == 0,
              what + ": same adjoints");
        if (mutation == 0 && at == 2.0)
          check(errors[0].empty() && outputs[0][0] == base[shape.expect[0]] &&
                    outputs[0][1] == base[shape.expect[1]] &&
                    adjoints[0][shape.expect[1]] == seed[1],
                what + ": selects the expected cells");
      }
    }
  }
}

// A scalar cell of a matrix or nested array, x[i, j] or a[k][i, j], has its
// own short path (fixed_scalar_cell). Compare it with validate_index on the
// same selection: the reference descriptor reads the first axis's logical
// extent from its input, which the short path refuses, and validate_index then
// selects the same cell and reports the same errors because that extent
// equals the fixed one. Reads go through the OP_INDEX_DYNAMIC kernel, updates
// through index_update_positions, which the retained loops' in-place writes
// use. Both layouts: packed (every selector in input 1) and direct (one input
// per selector, as lowering binds two or more data selectors).
namespace scalar_cell {

using Axis = DynamicIndexSpec::Axis;

struct Shape {
  const char* name;
  bool matrix_leaf;
  std::vector<int64_t> extents;  // axis order of the descriptor
};

// Strides as validate_index requires them: a matrix leaf is column-major,
// and each array axis has the product of the extents inside it.
std::vector<int64_t> strides(const Shape& s) {
  const size_t rank = s.extents.size();
  const size_t outer = rank - (s.matrix_leaf ? 2 : 0);
  std::vector<int64_t> out(rank);
  int64_t inner = 1;
  if (s.matrix_leaf) {
    out[outer] = 1;
    out[outer + 1] = s.extents[outer];
    inner = s.extents[outer] * s.extents[outer + 1];
  }
  for (size_t d = outer; d-- > 0;) {
    out[d] = inner;
    inner *= s.extents[d];
  }
  return out;
}

int64_t capacity(const Shape& s) {
  int64_t n = 1;
  for (int64_t e : s.extents) n *= e;
  return n;
}

const char* const kLabels[] = {"cell axis 1", "cell axis 2", "cell axis 3",
                               "cell axis 4", "cell axis 5"};

enum Mutation {
  kNone,
  kStride,      // one axis has the wrong stride
  kExtent,      // one axis has the wrong extent
  kSelected,    // selected_size 2
  kOffset,      // the last selector's offset is past its input
  kInputCount,  // the context has one input too many
  kMutations
};

struct Outcome {
  std::string error;
  double value = 0;
  std::vector<double> adjoint;
  double position = -1;
};

std::string describe(const std::exception& e, bool range) {
  return std::string(range ? "range:" : "logic:") + e.what();
}

// Runs one read or update. `reference` gives axis 0 a runtime logical extent
// read from slot 1 of its selector input, where the selector buffers keep
// that extent in both arms, so both arms see the same inputs.
Outcome run(const Shape& shape, bool direct, bool update, bool reference,
            Mutation mutation, size_t mutated_axis,
            const std::vector<double>& selectors) {
  const size_t rank = shape.extents.size();
  const std::vector<int64_t> stride = strides(shape);
  DynamicIndexSpec spec;
  spec.matrix_leaf = shape.matrix_leaf;
  spec.selected_size = mutation == kSelected ? 2 : 1;
  for (size_t d = 0; d < rank; ++d) {
    Axis a;
    a.kind = Axis::Single;
    a.extent = shape.extents[d];
    a.stride = stride[d];
    a.count = 1;
    a.selector_input = direct ? (int)d + 1 : 1;
    a.input_offset = direct ? 0 : (int64_t)d;
    a.label = update ? nullptr : kLabels[d];
    spec.axes.push_back(a);
  }
  if (mutation == kStride) spec.axes[mutated_axis].stride += 1;
  if (mutation == kExtent) spec.axes[mutated_axis].extent += 1;
  if (mutation == kOffset)
    spec.axes[rank - 1].input_offset += direct ? 2 : rank + 1;
  // Packed: selectors, then the extent of axis 0. Direct: each selector
  // input holds its selector, then the extent of axis 0.
  std::vector<std::vector<double>> buffers;
  const double extent0 = (double)spec.axes[0].extent;
  if (direct) {
    for (size_t d = 0; d < rank; ++d)
      buffers.push_back({selectors[d], extent0});
  } else {
    buffers.push_back(selectors);
    buffers.back().push_back(extent0);
  }
  if (reference) {
    spec.axes[0].extent_input = spec.axes[0].selector_input;
    spec.axes[0].extent_input_offset = direct ? 1 : (int64_t)rank;
  }
  const int selector_inputs = (int)buffers.size();
  if (direct) {
    spec.input_count = 1 + selector_inputs + (update ? 1 : 0);
    if (update) spec.rhs_input = spec.input_count - 1;
  }
  const int64_t cap = capacity(shape);
  std::vector<double> base((size_t)cap);
  for (int64_t i = 0; i < cap; ++i) base[(size_t)i] = 0.25 * (double)i - 1.5;
  double rhs = 9.75, out_value = 0, seed = -2.75;
  std::vector<double> out_cells((size_t)cap, 0.0);
  Outcome o;
  o.adjoint.assign((size_t)cap, 0.0);
  KernelCtx c{};
  c.in[0] = {base.data(), cap};
  for (int k = 0; k < selector_inputs; ++k)
    c.in[k + 1] = {buffers[(size_t)k].data(),
                   (int64_t)buffers[(size_t)k].size()};
  int n_in = 1 + selector_inputs;
  if (update) c.in[n_in++] = {&rhs, 1};
  if (mutation == kInputCount) c.in[n_in++] = {&rhs, 1};
  c.n_in = n_in;
  c.udata = &spec;
  try {
    if (update) {
      c.out = {out_cells.data(), cap};
      double position = -1;
      const int64_t n = index_update_positions(spec, c, &position, 1);
      if (n == 1) o.position = position;
    } else {
      c.out = {&out_value, 1};
      c.in_adj[0] = {o.adjoint.data(), cap};
      c.out_adj_vec = {&seed, 1};
      const Kernel& kernel = *find_kernel(OP_INDEX_DYNAMIC);
      kernel.forward(c);
      kernel.backward(c);
      o.value = out_value;
    }
  } catch (const std::out_of_range& e) {
    o.error = describe(e, true);
  } catch (const std::logic_error& e) {
    o.error = describe(e, false);
  }
  return o;
}

void compare(const std::string& what, const Outcome& got, const Outcome& want) {
  check(got.error == want.error,
        what + ": error '" + got.error + "' against '" + want.error + "'");
  check(std::memcmp(&got.value, &want.value, sizeof(double)) == 0,
        what + ": value");
  check(got.adjoint == want.adjoint, what + ": adjoint");
  check(got.position == want.position, what + ": position");
}

void tests() {
  const Shape shapes[] = {
      {"matrix cell", true, {3, 2}},
      {"cell of an array of vectors", false, {3, 2}},
      {"cell of a 2-D array", false, {2, 4}},
      {"array of matrices", true, {2, 3, 2}},
      {"array of arrays of matrices", true, {2, 2, 2, 3}},
      {"five axes, left to the general path", false, {2, 2, 2, 2, 2}},
  };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (const Shape& shape : shapes) {
    const size_t rank = shape.extents.size();
    const std::vector<int64_t> stride = strides(shape);
    std::vector<double> good(rank);
    for (size_t d = 0; d < rank; ++d)
      good[d] = (double)std::min<int64_t>(2, shape.extents[d]);
    for (const bool direct : {false, true}) {
      for (const bool update : {false, true}) {
        // KernelCtx has six inputs: the base, the selectors and the
        // right-hand side of an update, plus one for kInputCount.
        const size_t inputs = 1 + (direct ? rank : 1) + (update ? 1 : 0);
        if (inputs > 6) continue;
        const std::string where = std::string(shape.name) +
                                  (direct ? " direct" : " packed") +
                                  (update ? " update" : " read");
        // The fast arm must select the expected cell itself.
        int64_t want_cell = 0;
        for (size_t d = 0; d < rank; ++d)
          want_cell += ((int64_t)good[d] - 1) * stride[d];
        const Outcome fast = run(shape, direct, update, false, kNone, 0, good);
        check(fast.error.empty(), where + ": in range: " + fast.error);
        if (update)
          check(fast.position == (double)want_cell, where + ": the cell");
        else
          check(fast.value == 0.25 * (double)want_cell - 1.5 &&
                    fast.adjoint[(size_t)want_cell] == -2.75,
                where + ": the cell and its adjoint");
        compare(where, fast, run(shape, direct, update, true, kNone, 0, good));
        // Each selector value on each axis.
        for (size_t d = 0; d < rank; ++d) {
          const double extent = (double)shape.extents[d];
          for (double v : {-1.0, 0.0, 1.0, extent, extent + 1, 1.5, inf, nan}) {
            std::vector<double> sel = good;
            sel[d] = v;
            compare(where + " axis " + std::to_string(d) + " = " +
                        std::to_string(v),
                    run(shape, direct, update, false, kNone, 0, sel),
                    run(shape, direct, update, true, kNone, 0, sel));
          }
        }
        // Two bad selectors: the first axis is reported.
        std::vector<double> two = good;
        two.front() = 0;
        two.back() = (double)shape.extents.back() + 1;
        const Outcome first = run(shape, direct, update, false, kNone, 0, two);
        compare(where + " two bad selectors", first,
                run(shape, direct, update, true, kNone, 0, two));
        if (!update && rank <= 4)
          check(first.error.find(kLabels[0]) != std::string::npos,
                where + ": names the first axis: " + first.error);
        // Malformed descriptors: the short path refuses, so both arms give
        // validate_index's answer.
        for (int m = kStride; m < kMutations; ++m)
          if (m != kInputCount || inputs < 6)
            for (size_t d = 0; d < (m == kStride || m == kExtent ? rank : 1);
                 ++d)
              compare(where + " mutation " + std::to_string(m) + " axis " +
                          std::to_string(d),
                      run(shape, direct, update, false, (Mutation)m, d, good),
                      run(shape, direct, update, true, (Mutation)m, d, good));
      }
    }
  }
}

}  // namespace scalar_cell

static void direct_index_kernel_tests() {
  fixed_scalar_index_tests();
  scalar_cell::tests();
  strided_run_index_tests();
  const Kernel* dynamic_index = find_kernel(OP_INDEX_DYNAMIC);
  check(dynamic_index && dynamic_index->forward && dynamic_index->backward,
        "dynamic index kernel registered");
  if (!dynamic_index || !dynamic_index->forward || !dynamic_index->backward)
    return;

  DynamicIndexSpec packed_spec;
  packed_spec.matrix_leaf = true;
  packed_spec.axes = {
      {DynamicIndexSpec::Axis::Single, 2, 1, 1, 0},
      {DynamicIndexSpec::Axis::Range, 3, 2, 3, 1},
  };
  packed_spec.axes[1].count_input_offset = 2;
  packed_spec.selected_size = 3;
  double base[] = {1, 2, 3, 4, 5, 6};
  double selectors[] = {2, 1, 3};
  double packed_output[3] = {};
  double packed_base_adj[6] = {};
  double seed[] = {1, 2, 3};
  KernelCtx packed{};
  packed.n_in = 2;
  packed.in[0] = {base, 6};
  packed.in[1] = {selectors, 3};
  packed.in_adj[0] = {packed_base_adj, 6};
  packed.in_adj[1] = {nullptr, 3};
  packed.out = {packed_output, 3};
  packed.out_adj_vec = {seed, 3};
  packed.udata = &packed_spec;
  dynamic_index->forward(packed);
  dynamic_index->backward(packed);

  DynamicIndexSpec direct_spec = packed_spec;
  direct_spec.input_count = 4;
  direct_spec.axes[0].selector_input = 1;
  direct_spec.axes[0].input_offset = 0;
  direct_spec.axes[1].selector_input = 2;
  direct_spec.axes[1].input_offset = 0;
  direct_spec.axes[1].count_input = 3;
  direct_spec.axes[1].count_input_offset = 0;
  double row = 2, lower = 1, upper = 3;
  double direct_output[3] = {};
  double direct_base_adj[6] = {};
  KernelCtx direct{};
  direct.n_in = 4;
  direct.in[0] = {base, 6};
  direct.in[1] = {&row, 1};
  direct.in[2] = {&lower, 1};
  direct.in[3] = {&upper, 1};
  direct.in_adj[0] = {direct_base_adj, 6};
  direct.in_adj[1] = {nullptr, 1};
  direct.in_adj[2] = {nullptr, 1};
  direct.in_adj[3] = {nullptr, 1};
  direct.out = {direct_output, 3};
  direct.out_adj_vec = {seed, 3};
  direct.udata = &direct_spec;
  dynamic_index->forward(direct);
  dynamic_index->backward(direct);
  check(std::memcmp(packed_output, direct_output, sizeof(packed_output)) == 0,
        "direct index matches packed values bitwise");
  check(std::memcmp(packed_base_adj, direct_base_adj,
                    sizeof(packed_base_adj)) == 0,
        "direct index matches packed adjoints bitwise");

  upper = 0;
  dynamic_index->forward(direct);
  check(direct_output[0] == 0 && direct_output[1] == 0 && direct_output[2] == 0,
        "direct dynamic range supports zero selected values");
  upper = 4;
  lower = 4;
  try {
    dynamic_index->forward(direct);
    check(false, "direct index validates selectors");
  } catch (const std::out_of_range& error) {
    check(std::string(error.what()) == "structured index out of range",
          "direct index selector message");
  }
  lower = 1;
  direct.n_in = 3;
  try {
    dynamic_index->forward(direct);
    check(false, "direct index validates input arity");
  } catch (const std::logic_error& error) {
    check(std::string(error.what()) == "invalid structured index descriptor",
          "direct index arity message");
  }
  direct.n_in = 4;
  lower = 1;
  upper = 3;

  DynamicIndexSpec invalid_route = direct_spec;
  invalid_route.axes[0].selector_input = 0;
  direct.udata = &invalid_route;
  try {
    dynamic_index->forward(direct);
    check(false, "direct index rejects the base as a selector descriptor");
  } catch (const std::logic_error&) {
  }
  invalid_route = direct_spec;
  invalid_route.axes[1].count_input = 4;
  direct.udata = &invalid_route;
  try {
    dynamic_index->forward(direct);
    check(false, "direct index rejects an out-of-range count descriptor");
  } catch (const std::logic_error&) {
  }
  direct.udata = &direct_spec;

  DynamicIndexSpec extent_spec;
  extent_spec.input_count = 2;
  extent_spec.axes = {{DynamicIndexSpec::Axis::All, 4, 1, 4, 0}};
  extent_spec.axes[0].extent_input = 1;
  extent_spec.axes[0].extent_input_offset = 0;
  extent_spec.axes[0].count_input = 1;
  extent_spec.axes[0].count_input_offset = 0;
  extent_spec.selected_size = 4;
  double logical_extent = 2;
  double extent_output[4] = {-1, -1, -1, -1};
  KernelCtx extent{};
  extent.n_in = 2;
  extent.in[0] = {base, 4};
  extent.in[1] = {&logical_extent, 1};
  extent.out = {extent_output, 4};
  extent.udata = &extent_spec;
  dynamic_index->forward(extent);
  check(extent_output[0] == 1 && extent_output[1] == 2 &&
            extent_output[2] == 0 && extent_output[3] == 0,
        "direct logical extent preserves output capacity and zero fill");

  const Kernel* dynamic_update = find_kernel(OP_SET_INDEX_DYNAMIC);
  check(dynamic_update && dynamic_update->forward && dynamic_update->backward,
        "dynamic update kernel registered");
  if (!dynamic_update || !dynamic_update->forward || !dynamic_update->backward)
    return;

  DynamicIndexSpec packed_update;
  packed_update.matrix_leaf = true;
  packed_update.axes = {
      {DynamicIndexSpec::Axis::Single, 2, 1, 1, 0},
      {DynamicIndexSpec::Axis::Range, 3, 2, 3, 1},
  };
  packed_update.axes[1].count_input_offset = 2;
  packed_update.axes[1].extent_input_offset = 3;
  packed_update.selected_size = 3;
  double update_selectors[] = {2, 1, 3, 3};
  double update_rhs[] = {10, 20, 30};
  double update_seed[] = {1, 2, 3, 4, 5, 6};
  double packed_update_output[6] = {};
  double packed_update_base_adj[6] = {};
  double packed_update_rhs_adj[3] = {};
  KernelCtx packed_update_context{};
  packed_update_context.n_in = 3;
  packed_update_context.in[0] = {base, 6};
  packed_update_context.in[1] = {update_selectors, 4};
  packed_update_context.in[2] = {update_rhs, 3};
  packed_update_context.in_adj[0] = {packed_update_base_adj, 6};
  packed_update_context.in_adj[1] = {nullptr, 4};
  packed_update_context.in_adj[2] = {packed_update_rhs_adj, 3};
  packed_update_context.out = {packed_update_output, 6};
  packed_update_context.out_adj_vec = {update_seed, 6};
  packed_update_context.udata = &packed_update;
  dynamic_update->forward(packed_update_context);
  dynamic_update->backward(packed_update_context);

  DynamicIndexSpec direct_update = packed_update;
  direct_update.input_count = 6;
  direct_update.rhs_input = 5;
  direct_update.axes[0].selector_input = 1;
  direct_update.axes[0].input_offset = 0;
  direct_update.axes[1].selector_input = 2;
  direct_update.axes[1].input_offset = 0;
  direct_update.axes[1].count_input = 3;
  direct_update.axes[1].count_input_offset = 0;
  direct_update.axes[1].extent_input = 4;
  direct_update.axes[1].extent_input_offset = 0;
  double update_row = 2, update_lower = 1, update_upper = 3, update_extent = 3;
  double direct_update_output[6] = {};
  double direct_update_base_adj[6] = {};
  double direct_update_rhs_adj[3] = {};
  KernelCtx direct_update_context{};
  direct_update_context.n_in = 6;
  direct_update_context.in[0] = {base, 6};
  direct_update_context.in[1] = {&update_row, 1};
  direct_update_context.in[2] = {&update_lower, 1};
  direct_update_context.in[3] = {&update_upper, 1};
  direct_update_context.in[4] = {&update_extent, 1};
  direct_update_context.in[5] = {update_rhs, 3};
  direct_update_context.in_adj[0] = {direct_update_base_adj, 6};
  direct_update_context.in_adj[1] = {nullptr, 1};
  direct_update_context.in_adj[2] = {nullptr, 1};
  direct_update_context.in_adj[3] = {nullptr, 1};
  direct_update_context.in_adj[4] = {nullptr, 1};
  direct_update_context.in_adj[5] = {direct_update_rhs_adj, 3};
  direct_update_context.out = {direct_update_output, 6};
  direct_update_context.out_adj_vec = {update_seed, 6};
  direct_update_context.udata = &direct_update;
  dynamic_update->forward(direct_update_context);
  dynamic_update->backward(direct_update_context);
  check(std::memcmp(packed_update_output, direct_update_output,
                    sizeof(packed_update_output)) == 0,
        "direct update matches packed values bitwise");
  check(std::memcmp(packed_update_base_adj, direct_update_base_adj,
                    sizeof(packed_update_base_adj)) == 0 &&
            std::memcmp(packed_update_rhs_adj, direct_update_rhs_adj,
                        sizeof(packed_update_rhs_adj)) == 0,
        "direct update matches packed adjoints bitwise");

  direct_update_context.n_in = 5;
  try {
    dynamic_update->forward(direct_update_context);
    check(false, "direct update validates input arity");
  } catch (const std::logic_error&) {
  }
  direct_update_context.n_in = 6;
  DynamicIndexSpec invalid_update = direct_update;
  invalid_update.axes[1].count_input = invalid_update.rhs_input;
  direct_update_context.udata = &invalid_update;
  try {
    dynamic_update->forward(direct_update_context);
    check(false, "direct update rejects the RHS as a selector descriptor");
  } catch (const std::logic_error&) {
  }
  invalid_update = direct_update;
  invalid_update.rhs_input = -1;
  direct_update_context.udata = &invalid_update;
  try {
    dynamic_update->forward(direct_update_context);
    check(false, "direct update requires an explicit direct RHS");
  } catch (const std::logic_error&) {
  }
  DynamicIndexSpec invalid_read = direct_spec;
  invalid_read.rhs_input = direct_spec.input_count - 1;
  direct.udata = &invalid_read;
  try {
    dynamic_index->forward(direct);
    check(false, "direct read rejects an RHS descriptor");
  } catch (const std::logic_error&) {
  }
  direct.udata = &direct_spec;

  DynamicIndexSpec packed_duplicate;
  packed_duplicate.axes = {{DynamicIndexSpec::Axis::Multi, 4, 1, 3, 0}};
  packed_duplicate.axes[0].count_input_offset = 3;
  packed_duplicate.selected_size = 3;
  double duplicate_base[] = {1, 2, 3, 4};
  double duplicate_selector[] = {2, 2, 4, 3};
  double duplicate_values[] = {10, 20, 30};
  double duplicate_seed[] = {1, 2, 3, 4};
  double packed_duplicate_output[4] = {};
  double packed_duplicate_scratch[4] = {};
  double packed_duplicate_base_adj[4] = {};
  double packed_duplicate_rhs_adj[3] = {};
  KernelCtx packed_duplicate_context{};
  packed_duplicate_context.n_in = 3;
  packed_duplicate_context.in[0] = {duplicate_base, 4};
  packed_duplicate_context.in[1] = {duplicate_selector, 4};
  packed_duplicate_context.in[2] = {duplicate_values, 3};
  packed_duplicate_context.in_adj[0] = {packed_duplicate_base_adj, 4};
  packed_duplicate_context.in_adj[1] = {nullptr, 4};
  packed_duplicate_context.in_adj[2] = {packed_duplicate_rhs_adj, 3};
  packed_duplicate_context.out = {packed_duplicate_output, 4};
  packed_duplicate_context.out_adj_vec = {duplicate_seed, 4};
  packed_duplicate_context.scratch = packed_duplicate_scratch;
  packed_duplicate_context.udata = &packed_duplicate;
  dynamic_update->forward(packed_duplicate_context);
  dynamic_update->backward(packed_duplicate_context);

  DynamicIndexSpec direct_duplicate = packed_duplicate;
  direct_duplicate.input_count = 4;
  direct_duplicate.rhs_input = 3;
  direct_duplicate.axes[0].selector_input = 1;
  direct_duplicate.axes[0].input_offset = 0;
  direct_duplicate.axes[0].count_input = 2;
  direct_duplicate.axes[0].count_input_offset = 0;
  double duplicate_count = 3;
  double direct_duplicate_output[4] = {};
  double direct_duplicate_scratch[4] = {};
  double direct_duplicate_base_adj[4] = {};
  double direct_duplicate_rhs_adj[3] = {};
  KernelCtx direct_duplicate_context{};
  direct_duplicate_context.n_in = 4;
  direct_duplicate_context.in[0] = {duplicate_base, 4};
  direct_duplicate_context.in[1] = {duplicate_selector, 3};
  direct_duplicate_context.in[2] = {&duplicate_count, 1};
  direct_duplicate_context.in[3] = {duplicate_values, 3};
  direct_duplicate_context.in_adj[0] = {direct_duplicate_base_adj, 4};
  direct_duplicate_context.in_adj[1] = {nullptr, 3};
  direct_duplicate_context.in_adj[2] = {nullptr, 1};
  direct_duplicate_context.in_adj[3] = {direct_duplicate_rhs_adj, 3};
  direct_duplicate_context.out = {direct_duplicate_output, 4};
  direct_duplicate_context.out_adj_vec = {duplicate_seed, 4};
  direct_duplicate_context.scratch = direct_duplicate_scratch;
  direct_duplicate_context.udata = &direct_duplicate;
  dynamic_update->forward(direct_duplicate_context);
  dynamic_update->backward(direct_duplicate_context);
  check(std::memcmp(packed_duplicate_output, direct_duplicate_output,
                    sizeof(packed_duplicate_output)) == 0 &&
            std::memcmp(packed_duplicate_base_adj, direct_duplicate_base_adj,
                        sizeof(packed_duplicate_base_adj)) == 0 &&
            std::memcmp(packed_duplicate_rhs_adj, direct_duplicate_rhs_adj,
                        sizeof(packed_duplicate_rhs_adj)) == 0,
        "direct duplicate update matches packed value and adjoints bitwise");
  check(
      direct_duplicate_output[0] == 1 && direct_duplicate_output[1] == 20 &&
          direct_duplicate_output[2] == 3 && direct_duplicate_output[3] == 30 &&
          direct_duplicate_rhs_adj[0] == 0 &&
          direct_duplicate_rhs_adj[1] == 2 && direct_duplicate_rhs_adj[2] == 4,
      "direct duplicate update preserves last-write semantics");
}

// The structural kernel selects fixed-width outer-array elements and
// scatters their adjoints back to the chosen block only.
static void test_dynamic_slice_kernel() {
  const Kernel* k = find_kernel(OP_DYNAMIC_SLICE);
  double base[6] = {10, 11, 20, 21, 30, 31};
  double index = 2.0, out[2] = {0, 0};
  double base_adj[6] = {0, 0, 0, 0, 0, 0};
  double out_adj[2] = {3, 5};
  const int idata[1] = {3};
  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = Desc{base, 6};
  ctx.in[1] = Desc{&index, 1};
  ctx.out = Desc{out, 2};
  ctx.idata = idata;
  ctx.n_idata = 1;
  k->forward(ctx);
  if (out[0] != 20 || out[1] != 21) {
    ++failures;
    std::printf("FAIL dynamic slice selected the wrong block\n");
  }
  ctx.in_adj[0] = Desc{base_adj, 6};
  ctx.out_adj_vec = Desc{out_adj, 2};
  k->backward(ctx);
  const double want_adj[6] = {0, 0, 3, 5, 0, 0};
  if (!std::equal(std::begin(base_adj), std::end(base_adj), want_adj)) {
    ++failures;
    std::printf("FAIL dynamic slice scattered to the wrong block\n");
  }
  for (double bad : {0.0, 1.5, 4.0, std::numeric_limits<double>::quiet_NaN()}) {
    index = bad;
    bool threw = false;
    try {
      k->forward(ctx);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    if (!threw) {
      ++failures;
      std::printf("FAIL dynamic slice accepted invalid index %.17g\n", bad);
    }
  }
  KernelCtx malformed = ctx;
  malformed.in[0].len = 5;
  bool malformed_threw = false;
  try {
    k->forward(malformed);
  } catch (const std::logic_error&) {
    malformed_threw = true;
  }
  if (!malformed_threw) {
    ++failures;
    std::printf("FAIL dynamic slice accepted malformed geometry\n");
  }
}

int main() {
  direct_index_kernel_tests();
  test_dynamic_slice_kernel();
  if (failures == 0) std::printf("test_dynamic_index OK\n");
  return failures == 0 ? 0 : 1;
}
