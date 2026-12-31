// Pooled iterative activation/continuation dispatcher for recursive UDFs
// (OpKind::CallUdf). Guarantees zero native C++/JIT stack growth across
// arbitrarily deep direct or mutual recursion, RAII unwind safety on reject(),
// and exact single-sweep vs multi_sweep replay semantics.
#ifndef STANLI_STANLIR_UDF_HPP
#define STANLI_STANLIR_UDF_HPP

#include <stanli/stanlir_frame.hpp>
#include <stanli/stanlir_module.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace stanli {
namespace ir {

inline constexpr size_t kMaxUdfDepth = 100000;
inline constexpr size_t kMaxActivationBytes = 256ull * 1024ull * 1024ull;

struct UdfActivation {
  std::vector<double> vals;
  std::vector<double> adj;
  TapeArena tape;
  DynStoragePool dyn_pool;
  std::vector<KernelCtx> ctxs;
  std::vector<std::unique_ptr<KernelState>> states;
  std::vector<KernelState*> state_ptrs;
  std::vector<KernelStateStack> state_stacks;
  IrFrame frame{};
  uint32_t fn_idx = kNone;
  uint32_t bwd_fn = kNone;
  size_t charged_bytes = 0;
  bool sites_ready = false;
  bool is_lp = false;
  bool compensated = false;

  void bind_frame(const Module& m, const IrFrame& parent) {
    frame.vals = vals.empty() ? nullptr : vals.data();
    frame.n_vals = static_cast<int64_t>(vals.size());
    frame.adj = adj.empty() ? nullptr : adj.data();
    frame.n_adj = static_cast<int64_t>(adj.size());
    frame.data = parent.data;
    frame.pool = parent.pool;
    frame.ctxs = ctxs.empty() ? nullptr : ctxs.data();
    frame.n_ctxs = static_cast<int64_t>(ctxs.size());
    frame.eval_state = parent.eval_state;
    frame.states = state_ptrs.empty() ? nullptr : state_ptrs.data();
    frame.state_stacks = state_stacks.empty() ? nullptr : state_stacks.data();
    frame.module = &m;
    frame.op_cache = nullptr;
    frame.dyn_pool = &dyn_pool;
    frame.print_sink = parent.print_sink;
    frame.mode = parent.mode;
    frame.multi_sweep = parent.multi_sweep;
    frame.udf_ctx = parent.udf_ctx;
    frame.exception = nullptr;
    frame.reverse_ready = false;
    frame.skip_adj_zero_prefix = 0;
  }

  size_t approx_bytes() const noexcept {
    return sizeof(UdfActivation) + vals.capacity() * sizeof(double) +
           adj.capacity() * sizeof(double) +
           static_cast<size_t>(tape.f64_cap) * sizeof(double) +
           static_cast<size_t>(tape.bit_cap) +
           static_cast<size_t>(tape.trip_cap) * sizeof(int64_t) +
           dyn_pool.bytes_allocated();
  }

  UdfActivation() noexcept;
  ~UdfActivation();
  void reset_for_reuse() noexcept;
  void rewind_for_sweep() noexcept;
};

struct UdfActivationPool {
  std::vector<std::unique_ptr<UdfActivation>> free_list;
  std::vector<std::unique_ptr<UdfActivation>> retained;
  size_t act_cursor = 0;
  size_t live_bytes = 0;
  size_t depth_limit = kMaxUdfDepth;
  size_t byte_limit = kMaxActivationBytes;
  std::function<bool()> interrupt_check;

  void reset_all() noexcept;

  void rewind_cursor() noexcept { act_cursor = retained.size(); }

  size_t retained_count() const noexcept { return retained.size(); }
};

int32_t exec_call_udf_trampoline(const Module& m, uint32_t caller_fn,
                                 IrFrame& caller_frame, OpId call_op);

}  // namespace ir
}  // namespace stanli

#endif
