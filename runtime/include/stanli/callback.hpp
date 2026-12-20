// Shared state and argument packing for user callbacks retained by runtime
// algorithms (ODEs, algebra solvers, quadrature, and future map/DAE kernels).
#ifndef STANLI_CALLBACK_HPP
#define STANLI_CALLBACK_HPP

#include <stanli/container_shape.hpp>
#include <stanli/mir.hpp>
#include <stanli/rhs_arg.hpp>
#include <stanli/stanlir_runner.hpp>

#include <memory>

#include <map>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {

inline std::vector<int64_t> callback_matrix_dimensions(const RhsArg& arg) {
  if (arg.is_int || arg.rows < 0 || arg.cols < 0)
    throw std::invalid_argument(
        "matrix callback argument has no logical dimensions");
  const std::vector<int64_t> dims{arg.rows, arg.cols};
  if (arg.rows > std::numeric_limits<int>::max() ||
      arg.cols > std::numeric_limits<int>::max() ||
      checked_container_size(dims, "matrix callback argument") != arg.len)
    throw std::invalid_argument(
        "matrix callback argument dimensions do not match its values");
  return dims;
}

inline std::vector<int64_t> callback_array_dimensions(
    const RhsArg& arg, const mir::UnsizedView& view) {
  const size_t leaf_rank = view.leaf == mir::UnsizedLeaf::Matrix ? 2
                           : (view.leaf == mir::UnsizedLeaf::Vector ||
                              view.leaf == mir::UnsizedLeaf::RowVector)
                               ? 1
                               : 0;
  const int64_t count = arg.is_int && !arg.is_param ? arg.ints.size() : arg.len;
  auto dims = arg.dims;
  if (dims.empty() && view.depth == 1 && leaf_rank == 0) dims = {count};
  if (view.depth == 0 || dims.size() != view.depth + leaf_rank ||
      checked_container_size(dims, "callback array") != count)
    throw std::invalid_argument(
        "callback array dimensions do not match its values");
  return dims;
}

// A solver kernel reached a callback without its StanLIR program. Lowering
// never emits a solver op for a callback that StanLIR cannot express (it
// raises a compile error instead), so this is an internal error.
[[noreturn]] inline void missing_callback_program(const char* what) {
  throw std::logic_error(std::string(what) + " has no StanLIR program");
}

struct RetainedCallback {
  std::map<std::string, mir::FunDef> owned;
  std::map<std::string, const mir::FunDef*> funs_map;
  std::string callback_name;

  // Real callback arguments are packed in source order: runtime values into
  // the kernel's theta input and preparation constants into x_r. Scalar AD
  // activity is selected separately by the kernel variant. Constant integers
  // remain in each RhsArg; value-only solves may pass runtime integers in the
  // same inactive theta buffer. The StanLIR callback compiler uses these
  // bindings to reconstruct the callback's original positional signature.
  std::vector<RhsArg> args;
  std::vector<double> x_r;
  std::vector<int> x_i;
  // The compiled callback (callback_runner.hpp runs it), or null when the
  // compiler refused it; `prog_why` then says why.
  std::shared_ptr<const ir::StanLirProgram> prog;
  std::string prog_why;

  void adopt(const std::map<std::string, const mir::FunDef*>& src) {
    for (const auto& [name, def] : src) owned[name] = *def;
    for (const auto& [name, def] : owned) funs_map[name] = &def;
  }
  const mir::FunDef* callback() const {
    auto it = owned.find(callback_name);
    return it == owned.end() ? nullptr : &it->second;
  }
  const mir::FunDef* callback(const std::string& name) const {
    auto it = owned.find(name);
    return it == owned.end() ? nullptr : &it->second;
  }
  const std::map<std::string, const mir::FunDef*>* funs() const {
    return &funs_map;
  }
};

enum class CallbackFamily { Ode, Dae, Algebra, Quadrature };

// Compile `f` for `spec` into spec.prog, or leave it null and say why in
// spec.prog_why. `args` are the callback's bound arguments after its
// leading formals; an algebra system gets its synthetic leading time
// formal here (with_leading_time). `values_only`: no derivative of the
// solve leaves it (ir::compile_ode_callback). Returns whether it compiled.
bool compile_callback_program(RetainedCallback& spec, CallbackFamily family,
                              const mir::FunDef& f, int n_y,
                              const std::vector<RhsArg>& args,
                              bool values_only);

// spec.prog again when the solvers may use its own double Jacobian instead
// of a nested var evaluation (exact_direct_callback); null otherwise, with
// the reason in *why.
std::shared_ptr<const ir::StanLirProgram> direct_callback_program(
    const RetainedCallback& spec, std::string* why);

// The callback that a solver kernel's payload carries (OP_ODE,
// OP_ODE_ADJOINT, OP_DAE, OP_ALGEBRA_SOLVER, OP_QUADRATURE), or null for
// other kernels.
const RetainedCallback* solver_callback(uint16_t opcode, const void* udata);

// The user function name under which a solver kernel's payload stores its
// callback, or empty for other kernels.
const std::string& solver_callback_name(uint16_t opcode, const void* udata);

// Whether a solver kernel's callback may print or reject. A callback that
// did not compile has unknown effects, so it counts as one that may.
bool solver_callback_has_effect(uint16_t opcode, const void* udata);

// Backend-neutral classification and packing of retained callback arguments.
// A backend supplies only value acquisition and receives the RhsArg/x_r
// ordering and validation that the callback compiler expects. `is_data(i)`
// says whether argument i is data at the call, so that its values are
// constants of the callback.
template <typename Active, typename IsData, typename GetActive,
          typename GetReals, typename GetInts, typename Fail>
std::vector<Active> pack_callback_arguments(
    RetainedCallback& retained, const std::vector<mir::Expr>& exprs,
    size_t begin, size_t end, IsData&& is_data, GetActive&& get_active,
    GetReals&& get_reals, GetInts&& get_ints, Fail&& fail,
    bool runtime_values = false) {
  std::vector<Active> active;
  for (size_t i = begin; i < end; ++i) {
    const mir::Expr& arg = exprs[i];
    RhsArg binding;
    if (arg.unsized.leaf == mir::UnsizedLeaf::Int) {
      if (!runtime_values && !is_data(i)) {
        fail("integer callback argument " + std::to_string(i - begin + 1) +
             " is not data");
        continue;
      }
      binding.is_int = true;
      auto values = get_ints(i, binding);
      if (values) {
        binding.ints = std::move(*values);
      } else if (runtime_values) {
        auto value = get_active(i, binding);
        binding.is_param = true;
        binding.len = value.second;
        active.push_back(std::move(value.first));
      } else {
        fail("integer callback argument must be known at compile time");
        continue;
      }
    } else if (!runtime_values && is_data(i)) {
      std::vector<double> values = get_reals(i, binding);
      if (values.size() >
          static_cast<size_t>(std::numeric_limits<int>::max())) {
        fail("callback argument " + std::to_string(i - begin + 1) +
             " is too large");
        continue;
      }
      binding.len = static_cast<int>(values.size());
      binding.reals = values;
      retained.x_r.insert(retained.x_r.end(), values.begin(), values.end());
    } else {
      auto value = get_active(i, binding);
      binding.is_param = true;
      binding.len = value.second;
      active.push_back(std::move(value.first));
    }
    retained.args.push_back(std::move(binding));
  }
  return active;
}

}  // namespace stanli

#endif
