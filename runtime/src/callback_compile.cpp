// Compiling retained solver callbacks into StanLIR (callback.hpp).
#include <stanli/algebra.hpp>
#include <stanli/callback.hpp>
#include <stanli/dae.hpp>
#include <stanli/ode.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/stanlir_lower_mir.hpp>

namespace stanli {

bool compile_callback_program(RetainedCallback& spec, CallbackFamily family,
                              const mir::FunDef& f, int n_y,
                              const std::vector<RhsArg>& args) {
  const ir::FunMap& funs = *spec.funs();
  ir::LowerResult r;
  switch (family) {
    case CallbackFamily::Ode:
      r = ir::compile_ode_callback(f, funs, n_y, args);
      break;
    case CallbackFamily::Dae:
      r = ir::compile_dae_callback(f, funs, n_y, args);
      break;
    case CallbackFamily::Algebra:
      r = ir::compile_algebra_callback(with_leading_time(f), funs, n_y, args);
      break;
    case CallbackFamily::Quadrature:
      r = ir::compile_quadrature_callback(f, funs, args);
      break;
  }
  if (r.ok) {
    spec.prog = std::move(r.program);
    spec.prog_why.clear();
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

const RetainedCallback* solver_callback(uint16_t opcode, const void* udata) {
  if (udata == nullptr) return nullptr;
  switch (opcode) {
    case OP_ODE:
      return static_cast<const OdeSpec*>(udata);
    case OP_ODE_ADJOINT:
      return static_cast<const OdeAdjointSpec*>(udata);
    case OP_DAE:
      return static_cast<const DaeSpec*>(udata);
    case OP_ALGEBRA_SOLVER:
      return static_cast<const AlgebraSpec*>(udata);
    case OP_QUADRATURE:
      return static_cast<const QuadratureSpec*>(udata);
    default:
      return nullptr;
  }
}

bool solver_callback_has_effect(uint16_t opcode, const void* udata) {
  const RetainedCallback* callback = solver_callback(opcode, udata);
  return callback && (!callback->prog || callback->prog->has_effect);
}

}  // namespace stanli
