// One graph-kernel call over a flat buffer, and one callable constraint
// transform over a flat buffer: the two adapters that the MIR interpreter
// (mir_interp.hpp) uses to reach the same kernels and transforms as the
// graph. Values are laid out in one buffer of T (double or var); a call
// names where each input, its output and its scratch live in it.
#ifndef STANLI_KERNEL_CALL_HPP
#define STANLI_KERNEL_CALL_HPP

#include <stanli/callable_transform.hpp>
#include <stanli/kernel_types.hpp>

#include <stan/math/rev/core.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace stanli {

using KernelFn = void (*)(KernelCtx&);

struct KernelCall {
  uint16_t opcode = 0;
  uint8_t variant = 0;
  // Inputs that receive derivatives when the call runs over var. Integer
  // lanes are values in the buffer but are never autodiff operands.
  uint8_t input_adjoint_mask = 0x3f;
  int8_t n_in = 0;
  // Resolved once by bind_call.
  KernelFn forward = nullptr;
  KernelFn backward = nullptr;
  int32_t in[6] = {0, 0, 0, 0, 0, 0};
  int32_t in_len[6] = {0, 0, 0, 0, 0, 0};
  int32_t out = 0;
  int32_t out_len = 0;
  int32_t scratch = 0;
  int32_t scratch_len = 0;
  std::vector<int> idata;
  // Optional graph-kernel metadata, owned with the call.
  std::shared_ptr<void> udata_owner;
};

// A callable constraint transform. Its kind comes from the same descriptor
// graph lowering uses; it runs on double and on var.
struct TransformCall {
  CallableTransformKind kind = CallableTransformKind::Ordered;
  TransformDirection direction = TransformDirection::Constrain;
  int8_t n_in = 0;
  int32_t in[3] = {0, 0, 0};
  int32_t in_len[3] = {0, 0, 0};
  int32_t out = 0;
  int32_t out_len = 0;
  int32_t jac = 0;
  int32_t batch = 1;
  int32_t inner_raw = 0;
  int32_t out_rows = 0;
  int32_t out_cols = 0;
  int32_t in_rows = 0;
  int32_t in_cols = 0;
  // The Eigen type of a non-structured first input (1 vector, 2 row
  // vector, 3 matrix, 0 anything else) and its row count, so a check can
  // name a bad element as Stan Math does.
  uint8_t eigen = 0;
  int32_t rows = 0;
};

// Fill the forward context for `call` over the buffer `reg`.
void bind_call_fwd_ctx(const KernelCall& call, double* reg, KernelCtx& ctx,
                       EvalState* state);

// Resolve a call site once. False leaves the call unbound, so malformed or
// unavailable opcodes fail closed.
bool bind_call(KernelCall& call);

// A kernel's scratch_size takes an Op/Slot pair, not a call site, so a
// caller assembling a KernelCall by hand has to reconstruct that shape
// first. Null `scratch_size` means zero.
int64_t kernel_call_scratch(int64_t (*scratch_size)(const Op&, const Slot*),
                            uint16_t opcode, uint8_t variant, int8_t n_in,
                            const int32_t* in_len, int32_t out_len,
                            const int* idata, int64_t n_idata,
                            const void* udata);

// Run a graph-kernel call on a var buffer. The kernel still owns its value
// and pullback; this adapter only gathers and scatters the vari pointers.
void run_call_var(const KernelCall& call, stan::math::var* reg);

// Run one call forward through its resolved function. `state` is the
// caller's evaluation state (the draw stream for OP_RNG), or null.
void run_call(const KernelCall& call, double* reg, EvalState* state = nullptr);

// Reuse a caller-owned transient context.
void run_call(const KernelCall& call, double* reg, KernelCtx& ctx,
              EvalState* state);

void run_transform_call(const TransformCall& tr, double* reg);
void run_transform_call(const TransformCall& tr, stan::math::var* reg);

}  // namespace stanli

#endif
