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
#include <functional>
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
};

enum class CallbackFamily {
  Ode,
  Dae,
  Algebra,
  Quadrature,
  Covariance,
  LaplaceLl
};

enum class CallbackSlotRole : uint8_t {
  Time,
  State,
  StateDeriv,
  DummyTime,
  DummyState,
  Latent,
};

// One leading ABI input slot of a solver callback. The slot order defines both
// the StanLIR parameter list and which leading user formals receive each slot.
struct CallbackSlot {
  CallbackSlotRole role = CallbackSlotRole::DummyTime;
  const char* name = "";
  bool scalar = true;
  bool active = false;
  bool binds_formal = false;
};

struct CallbackContract {
  const char* what;
  uint8_t lead_slot_count;
  CallbackSlot lead_slots[3];
  bool solver_checks_size;

  constexpr size_t real_lead_formals() const noexcept {
    size_t n = 0;
    for (uint8_t i = 0; i < lead_slot_count; ++i)
      if (lead_slots[i].binds_formal) ++n;
    return n;
  }

  constexpr bool has_state_deriv() const noexcept {
    for (uint8_t i = 0; i < lead_slot_count; ++i)
      if (lead_slots[i].role == CallbackSlotRole::StateDeriv) return true;
    return false;
  }

  constexpr bool y_scalar() const noexcept {
    for (uint8_t i = 0; i < lead_slot_count; ++i) {
      if (lead_slots[i].role == CallbackSlotRole::State ||
          lead_slots[i].role == CallbackSlotRole::DummyState)
        return lead_slots[i].scalar;
    }
    return false;
  }
};

inline constexpr CallbackContract callback_contract(CallbackFamily family) {
  using R = CallbackSlotRole;
  switch (family) {
    case CallbackFamily::Ode:
      return {"right-hand side",
              2,
              {{R::Time, "t", true, false, true},
               {R::State, "y", false, true, true},
               {}},
              true};
    case CallbackFamily::Dae:
      return {"DAE residual",
              3,
              {{R::Time, "t", true, false, true},
               {R::State, "y", false, true, true},
               {R::StateDeriv, "yp", false, true, true}},
              false};
    case CallbackFamily::Algebra:
      return {"algebra system",
              2,
              {{R::DummyTime, "t", true, false, false},
               {R::State, "y", false, true, true},
               {}},
              true};
    case CallbackFamily::Quadrature:
      return {"integrand",
              2,
              {{R::Time, "t", true, false, true},
               {R::State, "y", true, true, true},
               {}},
              false};
    case CallbackFamily::Covariance:
      return {"covariance function",
              2,
              {{R::DummyTime, "t", true, false, false},
               {R::DummyState, "y", true, false, false},
               {}},
              false};
    case CallbackFamily::LaplaceLl:
      return {"Laplace likelihood",
              1,
              {{R::Latent, "theta", false, true, true}, {}, {}},
              false};
  }
  return {"callback", 0, {}, false};
}

// Total number of shape-header doubles prepended to packed theta when a
// callback has dynamic container arguments (zero for static callbacks).
inline int64_t dyn_callback_hdr_len(
    const std::vector<ir::CallbackArgLayout>& dyn_args) noexcept {
  int64_t n = 0;
  for (const ir::CallbackArgLayout& a : dyn_args) n += a.rank;
  return n;
}

// Validated packing plan derived once from `RhsArg` classifications and shared
// by callback compilation, x_r filtering, and Laplace likelihood compilation.
struct CallbackPackingPlan {
  int64_t n_param = 0;
  int64_t n_xr = 0;
  std::vector<ir::CallbackArgLayout> dyn_args;
  std::vector<double> packed_xr;
};

bool plan_callback_packing(const std::vector<RhsArg>& args,
                           const std::vector<double>* src_xr,
                           CallbackPackingPlan* plan, std::string* why,
                           const char* what = "callback");

// Filters runtime x_r entries matching non-constant, non-integer, non-param
// bindings in `args` and computes total packed param and x_r element counts.
// Returns false with an explanatory message in *why on contract violation.
bool filter_callback_xr(const std::vector<RhsArg>& args,
                        const std::vector<double>& src_xr, int64_t* n_param,
                        int64_t* n_xr, std::vector<double>* packed_xr,
                        std::string* why, const char* what = "callback");

namespace ir {
class RegionCalls;
struct RegionValue;
}  // namespace ir

// Compile `f` for `spec` into spec.prog, or leave it null and say why in
// spec.prog_why. `funs` supplies the user-function table `f` may call into.
// `args` are the callback's bound arguments after its leading formals.
// `values_only`: no derivative of the solve leaves it
// (ir::compile_ode_callback). Returns whether it compiled.
bool compile_callback_program(
    RetainedCallback& spec, CallbackFamily family, const mir::FunDef& f,
    const std::map<std::string, const mir::FunDef*>& funs, int n_y,
    const std::vector<RhsArg>& args, bool values_only,
    const std::function<bool(const mir::Expr&, ir::RegionCalls&,
                             ir::RegionValue*)>& higher_order = {});

// spec.prog again when the solvers may use its own double Jacobian instead
// of a nested var evaluation (exact_direct_callback); null otherwise, with
// the reason in *why.
std::shared_ptr<const ir::StanLirProgram> direct_callback_program(
    const RetainedCallback& spec, std::string* why);

// Whether `opcode` is a solver kernel carrying a RetainedCallback payload
// (OP_ODE, OP_ODE_ADJOINT, OP_DAE, OP_ALGEBRA_SOLVER, OP_QUADRATURE).
bool is_solver_opcode(uint16_t opcode);

// The callback that a solver kernel's payload carries (OP_ODE,
// OP_ODE_ADJOINT, OP_DAE, OP_ALGEBRA_SOLVER, OP_QUADRATURE), or null for
// other kernels.
const RetainedCallback* solver_callback(uint16_t opcode, const void* udata);

// The user function name under which a solver kernel's payload stores its
// callback, or empty for other kernels.
const std::string& solver_callback_name(uint16_t opcode, const void* udata);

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
      binding.is_int = true;
      auto values = get_ints(i, binding);
      if (values) {
        binding.ints = std::move(*values);
      } else {
        auto value = get_active(i, binding);
        if (binding.is_dyn) {
          binding.len = 0;
        } else {
          binding.is_param = true;
          binding.len = value.second;
        }
        active.push_back(std::move(value.first));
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
      if (binding.is_dyn) {
        binding.len = 0;
      } else {
        binding.is_param = true;
        binding.len = value.second;
      }
      active.push_back(std::move(value.first));
    }
    retained.args.push_back(std::move(binding));
  }
  return active;
}

}  // namespace stanli

#endif
