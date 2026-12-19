// The MIR interpreter's evaluation of a retained solver callback, the oracle
// that test_ode_prog compares the callbacks' StanLIR programs with.
#ifndef STANLI_TESTS_CALLBACK_ORACLE_HPP
#define STANLI_TESTS_CALLBACK_ORACLE_HPP

#include <stanli/callback.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/container_shape.hpp>
#include <stanli/mir_interp.hpp>

#include <stan/math/rev/fun/value_of.hpp>

#include <vector>

namespace stanli {

// Runtime integer lanes share the inactive theta input in value-only solves.
// Reconstruct serialized integer arrays only when a callback needs fallback.
template <typename T>
std::vector<int> callback_integer_values(const RhsArg& arg, const T* theta,
                                         size_t* at) {
  if (!arg.is_param) return arg.ints;
  std::vector<int> values;
  values.reserve(arg.len);
  for (int k = 0; k < arg.len; ++k)
    values.push_back(static_cast<int>(stan::math::value_of(theta[(*at)++])));
  if (arg.dims.size() > 1)
    return serialized_container_order(values, arg.dims, arg.dims.size());
  return values;
}

// Preserve complete geometry and convert graph buffers to the interpreter's
// serialized order at the call boundary. Simple positional calls stay cheap.
inline std::vector<double> interpret_retained_callback(
    MirInterp& interpreter, const mir::FunDef& function,
    const std::vector<std::vector<double>>& reals,
    const std::vector<std::vector<int>>& ints,
    const std::vector<RhsArg>& bindings,
    const std::vector<bool>* autodiff = nullptr) {
  bool matrix = false;
  for (const auto& view : function.arg_views)
    matrix |= view.leaf == mir::UnsizedLeaf::Matrix || view.depth > 1 ||
              (view.depth && (view.leaf == mir::UnsizedLeaf::Vector ||
                              view.leaf == mir::UnsizedLeaf::RowVector));
  if (!matrix) return interpreter.call(function, reals, ints, autodiff);
  if (function.arg_views.size() != function.arg_names.size() ||
      bindings.size() > function.arg_names.size())
    throw std::invalid_argument("callback argument metadata is incomplete");
  const size_t prefix = function.arg_names.size() - bindings.size();
  std::vector<MirInterp::Value> values;
  values.reserve(function.arg_names.size());
  size_t ri = 0, ii = 0;
  for (size_t k = 0; k < function.arg_names.size(); ++k) {
    const auto& view = function.arg_views[k];
    MirInterp::Value value;
    value.is_int = view.leaf == mir::UnsizedLeaf::Int;
    if (value.is_int) {
      if (ii >= ints.size())
        throw std::invalid_argument("missing callback integer argument");
      value.i = ints[ii++];
      value.r.assign(value.i.begin(), value.i.end());
    } else {
      if (ri >= reals.size())
        throw std::invalid_argument("missing callback real argument");
      value.r = reals[ri++];
    }
    if (view.depth && k >= prefix) {
      value.dims = callback_array_dimensions(bindings[k - prefix], view);
      if (value.r.size() != static_cast<size_t>(checked_container_size(
                                value.dims, "callback array")))
        throw std::invalid_argument("callback array value count mismatch");
      if (!value.is_int)
        value.r = serialized_container_order(value.r, value.dims, view.depth);
    } else if (view.depth == 0 && view.leaf == mir::UnsizedLeaf::Matrix) {
      if (k < prefix)
        throw std::invalid_argument(
            "matrix callback state has no logical dimensions");
      value.dims = callback_matrix_dimensions(bindings[k - prefix]);
      if (value.r.size() != static_cast<size_t>(bindings[k - prefix].len))
        throw std::invalid_argument("matrix callback value count mismatch");
    } else if (view.depth != 0 || (view.leaf != mir::UnsizedLeaf::Real &&
                                   view.leaf != mir::UnsizedLeaf::Int)) {
      value.dims = {static_cast<int64_t>(value.r.size())};
    }
    values.push_back(std::move(value));
  }
  if (ri != reals.size() || ii != ints.size())
    throw std::invalid_argument("unexpected callback arguments");
  return interpreter.call(function, values, autodiff).r;
}

}  // namespace stanli

#endif
