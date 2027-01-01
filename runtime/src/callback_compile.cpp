// Compiling retained solver callbacks into StanLIR (callback.hpp).
#include <stanli/algebra.hpp>
#include <stanli/callback.hpp>
#include <stanli/dae.hpp>
#include <stanli/laplace_marginal.hpp>
#include <stanli/ode.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/stanlir_lower_mir.hpp>

#include <stdexcept>
#include <vector>

namespace stanli {

bool plan_callback_packing(const std::vector<RhsArg>& args,
                           const std::vector<double>* src_xr,
                           CallbackPackingPlan* plan, std::string* why,
                           const char* what) {
  CallbackPackingPlan out;
  size_t at = 0;
  for (const RhsArg& a : args) {
    const RhsArgKind kind = classify_rhs_arg(a);
    switch (kind) {
      case RhsArgKind::Dynamic:
        if (a.rank < 1 || a.rank > ir::kMaxDynRank) {
          if (why) *why = "dynamic callback argument rank out of range";
          return false;
        }
        out.dyn_args.push_back(ir::CallbackArgLayout{
            true, a.rank, a.matrix_leaf, a.is_int, a.is_param && !a.is_int, 0});
        break;
      case RhsArgKind::KnownInt:
        break;
      case RhsArgKind::RuntimeParam:
        out.n_param += a.len;
        break;
      case RhsArgKind::KnownFiniteReal:
      case RhsArgKind::RuntimeData: {
        const size_t len = static_cast<size_t>(a.len);
        const bool is_runtime = kind == RhsArgKind::RuntimeData;
        if (src_xr != nullptr) {
          if (at + len > src_xr->size()) {
            if (why) *why = std::string(what) + " data arguments overrun x_r";
            return false;
          }
          if (is_runtime) {
            out.packed_xr.insert(out.packed_xr.end(), src_xr->begin() + at,
                                 src_xr->begin() + at + len);
          }
          at += len;
        }
        if (is_runtime) out.n_xr += a.len;
        break;
      }
    }
  }
  if (src_xr != nullptr && at != src_xr->size()) {
    if (why) *why = std::string(what) + " data arguments do not cover x_r";
    return false;
  }
  if (plan) *plan = std::move(out);
  return true;
}

bool filter_callback_xr(const std::vector<RhsArg>& args,
                        const std::vector<double>& src_xr, int64_t* n_param,
                        int64_t* n_xr, std::vector<double>* packed_xr,
                        std::string* why, const char* what) {
  CallbackPackingPlan plan;
  if (!plan_callback_packing(args, &src_xr, &plan, why, what)) return false;
  if (n_param) *n_param = plan.n_param;
  if (n_xr) *n_xr = plan.n_xr;
  if (packed_xr) *packed_xr = std::move(plan.packed_xr);
  return true;
}

bool compile_callback_program(
    RetainedCallback& spec, CallbackFamily family, const mir::FunDef& f,
    const std::map<std::string, const mir::FunDef*>& funs, int n_y,
    const std::vector<RhsArg>& args, bool values_only,
    const std::function<bool(const mir::Expr&, ir::RegionCalls&,
                             ir::RegionValue*)>& higher_order) {
  ir::LowerResult r = ir::compile_callback(family, f, funs, n_y, args,
                                           values_only, higher_order);
  if (r.ok) {
    // Validate x_r before mutating spec.prog / spec.x_r so failures leave spec
    // unchanged.
    std::vector<double> x_r;
    std::string why;
    if (!filter_callback_xr(args, spec.x_r, nullptr, nullptr, &x_r, &why))
      throw std::logic_error(why);
    if (x_r.size() != static_cast<size_t>(r.program->callback.n_xr))
      throw std::logic_error("callback x_r does not match its program");
    spec.prog = std::move(r.program);
    spec.prog_why.clear();
    spec.x_r = std::move(x_r);
  } else {
    spec.prog.reset();
    spec.prog_why = std::move(r.why);
  }
  return spec.prog != nullptr;
}

std::shared_ptr<const ir::StanLirProgram> direct_callback_program(
    const RetainedCallback& spec, std::string* why) {
  if (!spec.prog) {
    if (why) *why = "no compiled callback";
    return nullptr;
  }
  if (!ir::exact_direct_callback(*spec.prog, why)) return nullptr;
  return spec.prog;
}

namespace {

struct CallbackView {
  const RetainedCallback* cb = nullptr;
  const std::string* name = nullptr;
};

CallbackView describe_solver_callback(uint16_t opcode, const void* udata,
                                      bool* is_solver = nullptr) {
  bool matched = true;
  CallbackView out;
  switch (opcode) {
    case OP_ODE:
      if (udata != nullptr) {
        const auto* s = static_cast<const OdeSpec*>(udata);
        out = {s, &s->rhs_name};
      }
      break;
    case OP_ODE_ADJOINT:
      if (udata != nullptr) {
        const auto* s = static_cast<const OdeAdjointSpec*>(udata);
        out = {s, &s->rhs_name};
      }
      break;
    case OP_DAE:
      if (udata != nullptr) {
        const auto* s = static_cast<const DaeSpec*>(udata);
        out = {s, &s->residual_name};
      }
      break;
    case OP_ALGEBRA_SOLVER:
      if (udata != nullptr) {
        const auto* s = static_cast<const AlgebraSpec*>(udata);
        out = {s, &s->system_name};
      }
      break;
    case OP_QUADRATURE:
      if (udata != nullptr) {
        const auto* s = static_cast<const QuadratureSpec*>(udata);
        out = {s, &s->callback_name};
      }
      break;
    case OP_LAPLACE_MARGINAL:
    case OP_LAPLACE_LATENT_RNG:
    case OP_LAPLACE_LATENT_SOLVE:
      if (udata != nullptr) {
        const auto* s = static_cast<const LaplaceMarginalSpec*>(udata);
        out = {s, &s->callback_name};
      }
      break;
    default:
      matched = false;
      break;
  }
  if (is_solver != nullptr) *is_solver = matched;
  return out;
}

}  // namespace

bool is_solver_opcode(uint16_t opcode) {
  bool matched = false;
  (void)describe_solver_callback(opcode, nullptr, &matched);
  return matched;
}

const RetainedCallback* solver_callback(uint16_t opcode, const void* udata) {
  return describe_solver_callback(opcode, udata).cb;
}

const std::string& solver_callback_name(uint16_t opcode, const void* udata) {
  static const std::string kEmpty;
  const std::string* name = describe_solver_callback(opcode, udata).name;
  return name ? *name : kEmpty;
}

}  // namespace stanli
