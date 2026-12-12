// The kernel table: every opcode's forward, backward and contract, which
// StanLIR's CallKernel sites and the MIR interpreter's calls bind
// (find_kernel, bind_call).
#include <stanli/dense_blas.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/kernel_call.hpp>
#include <stanli/packet.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <atomic>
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

// Atomic so that a test flipping it cannot race a kernel on another thread.
static std::atomic<bool> g_fixed_small_matrices{true};
bool fixed_small_matrices() {
  return g_fixed_small_matrices.load(std::memory_order_relaxed);
}
void set_fixed_small_matrices(bool on) {
  g_fixed_small_matrices.store(on, std::memory_order_relaxed);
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
  return opcode < OP_COUNT_ ? names[opcode] : "OP_?";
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
  call.backward = nullptr;
  const Kernel* k = find_kernel(call.opcode);
  if (k == nullptr || k->forward == nullptr) return false;
  call.forward = k->forward;
  call.backward = k->backward;
  return true;
}

int64_t kernel_call_scratch(int64_t (*scratch_size)(const Op&, const Slot*),
                            uint16_t opcode, uint8_t variant, int8_t n_in,
                            const int32_t* in_len, int32_t out_len,
                            const int* idata, int64_t n_idata,
                            const void* udata) {
  if (scratch_size == nullptr) return 0;
  Op op;
  op.opcode = opcode;
  op.variant = variant;
  op.n_in = n_in;
  op.out = n_in;
  op.idata = idata;
  op.n_idata = n_idata;
  op.udata = udata;
  std::vector<Slot> slots((size_t)n_in + 1);
  for (int k = 0; k < n_in; ++k) {
    op.in[k] = k;
    slots[(size_t)k].len = in_len[k];
  }
  slots.back().len = out_len;
  return scratch_size(op, slots.data());
}

void run_call_var(const KernelCall& call, stan::math::var* reg) {
  using ArenaDoubles = stan::arena_t<std::vector<double>>;
  using ArenaVaris = stan::arena_t<std::vector<stan::math::vari*>>;
  if (call.forward == nullptr || call.backward == nullptr)
    throw std::logic_error("unbound kernel call var replay");

  std::array<int32_t, 6> in_offset{};
  int32_t total = 0;
  for (int k = 0; k < call.n_in; ++k) {
    in_offset[(size_t)k] = total;
    total += call.in_len[k];
  }
  const int32_t out_offset = total;
  total += call.out_len;
  const int32_t scratch_offset = total;
  total += call.scratch_len;

  ArenaDoubles values((size_t)total, 0.0);
  ArenaVaris input_varis;
  const bool active = call.input_adjoint_mask != 0;
  if (active) input_varis.reserve((size_t)out_offset);
  for (int k = 0; k < call.n_in; ++k) {
    for (int i = 0; i < call.in_len[k]; ++i) {
      const stan::math::var& x = reg[(size_t)(call.in[k] + i)];
      values[(size_t)(in_offset[(size_t)k] + i)] = x.val();
      if (active) input_varis.push_back(x.vi_);
    }
  }

  KernelCtx ctx;
  double* const value_base = values.empty() ? nullptr : values.data();
  ctx.n_in = call.n_in;
  for (int k = 0; k < call.n_in; ++k)
    ctx.in[k] = Desc{value_base ? value_base + in_offset[(size_t)k] : nullptr,
                     call.in_len[k]};
  ctx.out = Desc{value_base ? value_base + out_offset : nullptr, call.out_len};
  ctx.variant = call.variant;
  ctx.scratch = value_base ? value_base + scratch_offset : nullptr;
  ctx.idata = call.idata.data();
  ctx.n_idata = (int64_t)call.idata.size();
  ctx.udata = call.udata_owner.get();
  call.forward(ctx);

  ArenaVaris output_varis(active ? (size_t)call.out_len : 0);
  for (int i = 0; i < call.out_len; ++i) {
    reg[(size_t)(call.out + i)] =
        stan::math::var(values[(size_t)(out_offset + i)]);
    if (active) output_varis[(size_t)i] = reg[(size_t)(call.out + i)].vi_;
  }
  // Inactive calls still perform their forward computation and validation.
  // Their fresh constant outputs have no reverse edges to retain.
  if (!active) return;

  ArenaDoubles adjoints((size_t)total, 0.0);
  const KernelFn backward = call.backward;
  const uint8_t variant = call.variant;
  const uint8_t input_adjoint_mask = call.input_adjoint_mask;
  const int8_t n_in = call.n_in;
  std::array<int32_t, 6> in_len{};
  for (int k = 0; k < n_in; ++k) in_len[(size_t)k] = call.in_len[k];
  const int32_t out_len = call.out_len;
  const stan::arena_t<std::vector<int>> idata(call.idata.begin(),
                                              call.idata.end());
  const void* const udata = call.udata_owner.get();
  stan::math::reverse_pass_callback([backward, variant, input_adjoint_mask,
                                     n_in, in_len, out_len, idata, udata,
                                     values, adjoints, input_varis,
                                     output_varis, in_offset, out_offset,
                                     scratch_offset]() mutable {
    std::fill(adjoints.begin(), adjoints.end(), 0.0);
    KernelCtx reverse;
    double* const value_base = values.empty() ? nullptr : values.data();
    double* const adjoint_base = adjoints.empty() ? nullptr : adjoints.data();
    reverse.n_in = n_in;
    for (int k = 0; k < n_in; ++k) {
      reverse.in[k] =
          Desc{value_base ? value_base + in_offset[(size_t)k] : nullptr,
               in_len[(size_t)k]};
      reverse.in_adj[k] =
          (input_adjoint_mask & (uint8_t)(1u << k))
              ? Desc{adjoint_base ? adjoint_base + in_offset[(size_t)k]
                                  : nullptr,
                     in_len[(size_t)k]}
              : Desc{nullptr, in_len[(size_t)k]};
    }
    reverse.out = Desc{value_base ? value_base + out_offset : nullptr, out_len};
    reverse.variant = variant;
    reverse.scratch = value_base ? value_base + scratch_offset : nullptr;
    reverse.idata = idata.data();
    reverse.n_idata = (int64_t)idata.size();
    reverse.udata = udata;
    for (int i = 0; i < out_len; ++i)
      adjoints[(size_t)(out_offset + i)] = output_varis[(size_t)i]->adj_;
    reverse.out_adj_vec =
        Desc{adjoint_base ? adjoint_base + out_offset : nullptr, out_len};
    reverse.out_adj = out_len == 1 ? output_varis[0]->adj_ : 0.0;
    backward(reverse);

    size_t vari_at = input_varis.size();
    for (int k = n_in; k-- > 0;) {
      vari_at -= (size_t)in_len[(size_t)k];
      if (!(input_adjoint_mask & (uint8_t)(1u << k))) continue;
      for (int i = in_len[(size_t)k]; i-- > 0;)
        input_varis[vari_at + (size_t)i]->adj_ +=
            adjoints[(size_t)(in_offset[(size_t)k] + i)];
    }
  });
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
void register_legacy_kernels();
void register_matrix_kernels();
void register_library_kernels();
void register_algebra_kernels();
void register_quadrature_kernels();
void register_ode_kernels();
void register_dae_kernels();
void register_ode_adjoint_kernels();
void register_constrain_kernels();
void register_eltwise_kernels();
void register_scalar_binary_kernels();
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
  register_legacy_kernels();
  register_matrix_kernels();
  register_library_kernels();
  register_algebra_kernels();
  register_quadrature_kernels();
  register_ode_kernels();
  register_dae_kernels();
  register_ode_adjoint_kernels();
  register_constrain_kernels();
  register_message_kernels();
  register_rng_kernel();
  register_eltwise_kernels();
  register_scalar_binary_kernels();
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
