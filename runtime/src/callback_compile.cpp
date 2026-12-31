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

bool compile_callback_program(
    RetainedCallback& spec, CallbackFamily family, const mir::FunDef& f,
    const std::map<std::string, const mir::FunDef*>& funs, int n_y,
    const std::vector<RhsArg>& args, bool values_only,
    const std::function<bool(const mir::Expr&, ir::RegionCalls&,
                             ir::RegionValue*)>& higher_order) {
  ir::LowerResult r;
  switch (family) {
    case CallbackFamily::Ode:
      r = ir::compile_ode_callback(f, funs, n_y, args, values_only,
                                   higher_order);
      break;
    case CallbackFamily::Dae:
      r = ir::compile_dae_callback(f, funs, n_y, args, values_only,
                                   higher_order);
      break;
    case CallbackFamily::Algebra:
      r = ir::compile_algebra_callback(with_leading_time(f), funs, n_y, args,
                                       values_only, higher_order);
      break;
    case CallbackFamily::Quadrature:
      r = ir::compile_quadrature_callback(f, funs, args, values_only,
                                          higher_order);
      break;
    case CallbackFamily::Covariance:
      r = ir::compile_covariance_callback(f, funs, n_y, args, values_only,
                                          higher_order);
      break;
  }
  if (r.ok) {
    spec.prog = std::move(r.program);
    spec.prog_why.clear();
    // x_r keeps the data arguments that the program reads at run time, in
    // order. The ones bound as constants (binds_as_constant) leave it.
    std::vector<double> x_r;
    size_t at = 0;
    for (const RhsArg& a : args) {
      if (a.is_param || a.is_int || a.is_dyn) continue;
      const size_t len = static_cast<size_t>(a.len);
      if (at + len > spec.x_r.size())
        throw std::logic_error("callback data arguments overrun x_r");
      if (!binds_as_constant(a))
        x_r.insert(x_r.end(), spec.x_r.begin() + at,
                   spec.x_r.begin() + at + len);
      at += len;
    }
    if (at != spec.x_r.size())
      throw std::logic_error("callback data arguments do not cover x_r");
    if (x_r.size() != static_cast<size_t>(spec.prog->callback.n_xr))
      throw std::logic_error("callback x_r does not match its program");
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
