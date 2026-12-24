// One graph-kernel call over a flat buffer: the adapter that callers and tests
// use to reach the same kernels as StanLIR. Values are laid out in one flat
// buffer; a call names where each input, its output and its scratch live in it.
#ifndef STANLI_KERNEL_CALL_HPP
#define STANLI_KERNEL_CALL_HPP

#include <stanli/kernel_types.hpp>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli {

using KernelFn = void (*)(KernelCtx&);

struct KernelCall {
  uint16_t opcode = 0;
  uint8_t variant = 0;
  int8_t n_in = 0;
  // Resolved once by bind_call.
  KernelFn forward = nullptr;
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

// Fill the forward context for `call` over the buffer `reg`.
void bind_call_fwd_ctx(const KernelCall& call, double* reg, KernelCtx& ctx,
                       EvalState* state);

// Resolve a call site once. False leaves the call unbound, so malformed or
// unavailable opcodes fail closed.
bool bind_call(KernelCall& call);

// The shape that a kernel's scratch_size and make_state read for `call`,
// with the same udata that the call's forward receives. Throws
// std::invalid_argument when n_in is outside [0, KernelShape::kMaxInputs].
inline KernelShape call_shape(const KernelCall& call) {
  if (call.n_in < 0 || call.n_in > KernelShape::kMaxInputs)
    throw std::invalid_argument("call_shape: kernel input count " +
                                std::to_string(call.n_in) + " is outside [0, " +
                                std::to_string(KernelShape::kMaxInputs) + "]");
  KernelShape shape;
  shape.opcode = call.opcode;
  shape.variant = call.variant;
  shape.n_in = call.n_in;
  for (int k = 0; k < call.n_in; ++k) shape.in_len[k] = call.in_len[k];
  shape.out_len = call.out_len;
  shape.idata = call.idata.empty() ? nullptr : call.idata.data();
  shape.n_idata = (int64_t)call.idata.size();
  shape.udata = call.udata_owner.get();
  return shape;
}

// Run one call forward through its resolved function. `state` is the
// caller's evaluation state (the draw stream for OP_RNG), or null.
void run_call(const KernelCall& call, double* reg, EvalState* state = nullptr);

// Reuse a caller-owned transient context.
void run_call(const KernelCall& call, double* reg, KernelCtx& ctx,
              EvalState* state);

}  // namespace stanli

#endif
