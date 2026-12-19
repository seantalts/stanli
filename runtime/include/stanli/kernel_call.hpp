// One graph-kernel call over a flat buffer, and one callable constraint
// transform over a flat buffer: the adapters that the MIR interpreter
// (mir_interp.hpp) and constraint kernels use to reach the same kernels
// and transforms as the graph. Values are laid out in one flat buffer;
// a call names where each input, its output and its scratch live in it.
#ifndef STANLI_KERNEL_CALL_HPP
#define STANLI_KERNEL_CALL_HPP

#include <stanli/callable_transform.hpp>
#include <stanli/kernel_types.hpp>

#include <stan/math/rev/core/var_value_fwd_declare.hpp>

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
  // Whether a structured transform's constrained leaf is a matrix
  // (structured::Shape::is_matrix).
  bool matrix = false;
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

void run_transform_call(const TransformCall& tr, double* reg);
// stan::math::var, which only the definition needs complete.
void run_transform_call(const TransformCall& tr,
                        stan::math::var_value<double>* reg);

}  // namespace stanli

#endif
