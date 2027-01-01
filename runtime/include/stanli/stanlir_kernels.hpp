// Declarations for StanLIR specialized kernels, row reductions, block-SIMD
// eligibility, and kernel-site binding.
#ifndef STANLI_STANLIR_KERNELS_HPP
#define STANLI_STANLIR_KERNELS_HPP

#include <stanli/stanlir_module.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace stanli {
namespace ir {

// Whether `opcode` is a row of STANLI_SCALAR_UNARY_LIST (UnaryOp::Table).
bool is_table_unary(uint32_t opcode);

// How many blocks of trips the interpreter has run (kForBlock), process-wide.
uint64_t interp_block_runs();

// Whether a kForBlock loop body is eligible for 64-lane SIMD execution and
// chunk-64 reduction.
bool block_simd_eligible(const Module& m, const Function& fn,
                         uint32_t body_reg);

// Marks kForChunkReduce on eligible forward kForBlock loops in a standalone
// function (no AD partner). For gradient programs, ReverseAd marks
// kForChunkReduce jointly on matching plain/AD loop pairs. All engines
// (Interp, JIT SoA, JIT reg-fused) share the canonical 4xF64X2 chunk tree +
// cold !isfinite replay, so finite-sum cancellations (e.g. [DBL_MAX, DBL_MAX,
// -DBL_MAX] -> exact DBL_MAX) match bit-for-bit across all engines.
void mark_chunk_reduce_loops(Module& m, uint32_t fn_idx);

// The short log_sum_exp, of n <= kShortLogSumExp (stanlir_ops.hpp)
// elements x[0, n), and its pullback: short_lse.hpp states them, and the
// interpreter (reduce_value, reduce_pullback), its short-reduce kernels and
// OP_REDUCE_ROWS all compute them from there, so every engine gets the same
// bits. A longer log_sum_exp takes Stan Math's form.

// The Reduce op `op` with law `law` and aux `aux` over x[0, n), and its
// pullback with result y and seed t into c[0, n): the interpreter's own
// reduce_value and reduce_pullback, which OP_REDUCE_ROWS applies to each row.
double reduce_row_value(ReduceOp op, uint8_t law, uint32_t aux, const double* x,
                        int64_t n);
void reduce_row_pullback(ReduceOp op, const double* x, int64_t n, double y,
                         double t, double* c);
// Stan Math's log_sum_exp of x[0, n), except that a NaN element always gives
// NaN. Eigen's maxCoeff need not propagate a NaN (it can return an infinity
// found in another packet lane), and Stan Math then returns that infinity
// without looking at the other elements.
double log_sum_exp_value(const double* x, int64_t n);
// The law of a Max or Min Reduce over values without autodiff: a NaN
// element gives NaN. Law 0, for autodiff values, scans as Stan Math does a
// Matrix<var>: a NaN counts only as the first value.
inline constexpr uint8_t kExtremaPropagateNan = 1;

// max (maximum) or min of x[0, n), -inf or +inf when n == 0: the Reduce op's
// value, which the lowerer and the MIR interpreter also fold with. The scan
// keeps the first extremum with strict comparisons, so of +0 and -0 the
// first wins, and x[0] wins when it is a NaN. With `propagate_nan` any NaN
// element gives the first NaN: max([0, NaN, 2, 3]) is NaN, as Stan Math's
// Eigen reduction of a data vector propagates it, where the plain scan
// gives 3.
double extremum_value(const double* x, int64_t n, bool maximum,
                      bool propagate_nan);

// Specialized noexcept Core kernels for lowered Reduce and ReduceRule ops.
void reduce_short_lse_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_short_lse_bwd_kernel(KernelCtx& ctx) noexcept;
void reduce_plain_sum_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_sum_bwd_kernel(KernelCtx& ctx) noexcept;
void reduce_plain_max_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_plain_min_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_extrema_bwd_kernel(KernelCtx& ctx) noexcept;
void reduce_generic_fwd_kernel(KernelCtx& ctx) noexcept;
void reduce_generic_bwd_kernel(KernelCtx& ctx) noexcept;

// log1m, log_sum_exp, log_diff_exp, multiply_log and log_mix by
// STANLI_JIT_SPECIAL_* id: the value, and the partials times t added to
// adj[0..2], as the interpreter and generated code compute them.
double special_value(uint32_t id, double a, double b, double c);
void special_pullback(uint32_t id, double a, double b, double c, double y,
                      double t, double* adj);

// OP_DOT's forward value for a[0, n) and b[0, n) and its variant (0 or
// kDotEigen); the kernel itself calls this function.
double dot_value(const double* __restrict a, const double* __restrict b,
                 int64_t n, uint32_t variant) noexcept;
// One side of OP_DOT's pullback, scattered into a run: c[k] += seed * x[k]
// for k in [0, n).
void dot_pullback(double* __restrict c, const double* __restrict x, int64_t n,
                  double seed) noexcept;

// A KernelSite bound to the registered kernel for `opcode` and sized for
// these input and output lengths (scratch, state, primal reads). Returns
// false when no kernel is registered.
bool bind_kernel_site(uint16_t opcode, uint8_t variant,
                      const std::vector<int64_t>& in_len, int64_t out_len,
                      std::vector<int32_t> idata,
                      std::shared_ptr<const void> udata, KernelSite* site);

// Runtime shape descriptor passed to fail-closed DynKernelSpec callbacks.
struct DynKernelShape {
  uint32_t rank = 0;
  int32_t dims[4] = {1, 1, 1, 1};
  int64_t len = 0;
};

// Explicit whitelist entry for CallKernel opcodes permitted to run with kDyn
// operands or outputs. Returns nullptr for anything not whitelisted. All three
// function pointers are guaranteed non-null on every returned entry.
struct DynKernelSpec {
  uint16_t opcode = 0;
  bool (*validate_and_shape)(const DynKernelShape* ins, int n_in,
                             uint8_t variant, DynKernelShape* out) = nullptr;
  int64_t (*scratch_doubles)(const DynKernelShape* ins, int n_in,
                             uint8_t variant, bool unit_seed) = nullptr;
  int64_t (*fill_idata)(const DynKernelShape* ins, int n_in, uint8_t variant,
                        int32_t* dst, int64_t cap) = nullptr;
  bool may_use_scratch = false;
  bool allow_stateful = false;
  uint8_t allow_i32_in_mask = 0;
  bool allow_i32_out = false;
  uint8_t req_matrix_leaf_mask = 0;
  bool out_matrix_leaf = false;
};

const DynKernelSpec* dyn_kernel_spec(uint16_t opcode) noexcept;
// Bind a fail-closed dynamic CallKernel site from the DynKernelSpec table.
// Derives placeholder input lengths and idata from the spec and returns false
// if `opcode` is not whitelisted or disallowed.
bool bind_dyn_kernel_site(uint16_t opcode, uint8_t variant, int n_in,
                          uint8_t adjoint_mask, KernelSite* site);
bool is_dyn_solver_opcode(uint16_t opcode) noexcept;

// Optional dynamic-op execution telemetry (compiled out unless
// STANLI_DYN_TELEMETRY=1 is defined).
void dyn_telemetry_reset() noexcept;
uint64_t dyn_telemetry_ops_executed() noexcept;
uint64_t dyn_telemetry_kernels_executed() noexcept;

}  // namespace ir
}  // namespace stanli

#endif
