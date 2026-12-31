// The kernel table: every opcode's forward, backward and contract, which
// StanLIR's CallKernel sites and the MIR interpreter's calls bind
// (find_kernel, bind_call).
#include <stanli/dense_blas.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/kernel_call.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace stanli {

static Kernel g_table[OP_COUNT_];

Kernel& kernel(uint16_t opcode) {
  assert(opcode < OP_COUNT_);
  return g_table[opcode];
}

const char* opcode_name(uint16_t opcode) {
  static const char* const names[] = {
      "OP_NONE_",
#define STANLI_OPCODE_NAME(name) #name,
#define STANLI_DENSITY_OPCODE_NAME(code, fn, ...) #code,
#define STANLI_UNARY_OPCODE_NAME(code, fn, value, delta, topology) #code,
      STANLI_ALL_OPCODES(STANLI_OPCODE_NAME, STANLI_DENSITY_OPCODE_NAME,
                         STANLI_UNARY_OPCODE_NAME)
#undef STANLI_OPCODE_NAME
#undef STANLI_DENSITY_OPCODE_NAME
#undef STANLI_UNARY_OPCODE_NAME
  };
  if (opcode < OP_COUNT_) return names[opcode];
  static const char* const stdlib_names[] = {
#define STANLI_STDLIB_OPCODE_NAME(code, fn, ...) #code,
      STANLI_STDLIB_DENSITY_LIST(STANLI_STDLIB_OPCODE_NAME)
          STANLI_STDLIB_LPMF_LIST(STANLI_STDLIB_OPCODE_NAME)
              STANLI_STDLIB_CDF_LIST(STANLI_STDLIB_OPCODE_NAME)
                  STANLI_STDLIB_INT_CDF_LIST(STANLI_STDLIB_OPCODE_NAME)
#undef STANLI_STDLIB_OPCODE_NAME
  };
  if (is_stdlib_density_id(opcode))
    return stdlib_names[opcode - kStdlibDensityBase];
  return "OP_?";
}

void register_kernel(uint16_t opcode, Kernel k) {
  if (opcode >= OP_COUNT_)
    throw std::logic_error("register_kernel: opcode out of range");
  if (g_table[opcode].forward != nullptr)
    throw std::logic_error(std::string("register_kernel: ") +
                           opcode_name(opcode) + " is already registered");
  g_table[opcode] = k;
}

static void ensure_registered();
void ensure_kernels_registered() { ensure_registered(); }

const Kernel* find_kernel(uint16_t opcode) {
  ensure_registered();
  if (opcode >= OP_COUNT_) return nullptr;
  const Kernel& k = g_table[opcode];
  return k.forward ? &k : nullptr;
}

// Kernel-call support (kernel_call.hpp): the MIR interpreter invoking a graph
// kernel over a flat buffer.
// Only pointer fields vary with a register-file base. Dispatch and the
// integer/shape metadata are immutable call-site facts, so builders resolve
// the former once and a program invocation reuses one context packet across
// all of its CALL instructions.
void bind_call_fwd_ctx(const KernelCall& call, double* reg, KernelCtx& ctx,
                       EvalState* state) {
  ctx.n_in = call.n_in;
  for (int k = 0; k < call.n_in; ++k)
    ctx.in[k] = Desc{reg + call.in[k], call.in_len[k]};
  ctx.out = Desc{reg + call.out, call.out_len};
  ctx.variant = call.variant;
  ctx.scratch = reg + call.scratch;
  ctx.idata = call.idata.data();
  ctx.n_idata = (int64_t)call.idata.size();
  ctx.udata = call.udata_owner.get();
  // Not a call-site fact: the draw stream belongs to the evaluation, so it
  // is rebound with the pointer fields rather than resolved once.
  ctx.eval_state = state;
}

bool bind_call(KernelCall& call) {
  call.forward = nullptr;
  const Kernel* k = find_kernel(call.opcode);
  if (k == nullptr || k->forward == nullptr) return false;
  call.forward = k->forward;
  return true;
}

void run_call(const KernelCall& call, double* reg, KernelCtx& ctx,
              EvalState* state) {
  if (call.forward == nullptr)
    throw std::logic_error("unbound kernel call forward");
  bind_call_fwd_ctx(call, reg, ctx, state);
  call.forward(ctx);
}

void run_call(const KernelCall& call, double* reg, EvalState* state) {
  KernelCtx ctx;
  run_call(call, reg, ctx, state);
}

void register_elementwise_kernels();
void register_density_kernels();
void register_probability_fns_kernels();
void register_matrix_kernels();
void register_library_kernels();
void register_algebra_kernels();
void register_quadrature_kernels();
void register_laplace_marginal_kernels();
void register_ode_kernels();
void register_dae_kernels();
void register_ode_adjoint_kernels();
void register_constrain_kernels();
void register_eltwise_kernels();
void register_scalar_binary_kernels();
void register_complex_scalar_kernel();
void register_scalar_unary_ad_kernels();
void register_mixture_kernels();
void register_message_kernels();
void register_rng_kernel();
void register_reduce_sum_kernel();
void register_parfor_loop_kernel();

static void register_all_kernels() {
  register_elementwise_kernels();
  register_density_kernels();
  register_probability_fns_kernels();
  register_matrix_kernels();
  register_library_kernels();
  register_algebra_kernels();
  register_quadrature_kernels();
  register_laplace_marginal_kernels();
  register_ode_kernels();
  register_dae_kernels();
  register_ode_adjoint_kernels();
  register_constrain_kernels();
  register_message_kernels();
  register_rng_kernel();
  register_eltwise_kernels();
  register_scalar_binary_kernels();
  register_complex_scalar_kernel();
  register_scalar_unary_ad_kernels();
  register_mixture_kernels();
  register_reduce_sum_kernel();
  register_parfor_loop_kernel();
}

// A built-in opcode registered twice is a build defect. The registration
// runs once, and every later call throws the same error: a second attempt
// would start from a half-filled table and report the wrong opcode. The
// runtime may not write to stderr or abort (tools/check_no_stdio.sh).
static void ensure_registered() {
  static const std::string error = []() -> std::string {
    try {
      register_all_kernels();
    } catch (const std::exception& e) {
      return e.what();
    }
    return {};
  }();
  if (!error.empty()) throw std::logic_error(error);
}

}  // namespace stanli
