#include <stanli/row_kernel.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stanlir_parfor.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

namespace stanli {

namespace {
// Set only by tests (RowSplitScope) on one thread; read on every call, so
// a plain relaxed atomic rather than a thread_local lookup.
std::atomic<int64_t> g_forced_chunks{0};

int64_t switch_chunks() {
  static const int64_t chunks = [] {
    const char* v = debug_env("STANLI_ROW_CHUNKS");
    return v ? std::max<int64_t>(0, std::atoll(v)) : int64_t(0);
  }();
  return chunks;
}
}  // namespace

RowSplitScope::RowSplitScope(int64_t chunks)
    : previous_(g_forced_chunks.load(std::memory_order_relaxed)) {
  g_forced_chunks.store(chunks, std::memory_order_relaxed);
}
RowSplitScope::~RowSplitScope() {
  g_forced_chunks.store(previous_, std::memory_order_relaxed);
}

RowPlan row_plan(int64_t rows, double ns_per_row, int64_t align) {
  RowPlan p;
  p.rows = std::max<int64_t>(rows, 0);
  p.align = std::max<int64_t>(align, 1);
  p.work_ns = double(p.rows) * ns_per_row;
  const int64_t most = p.rows / p.align;  // chunks of at least `align` rows
  int64_t want = 1;
  const int64_t scoped = g_forced_chunks.load(std::memory_order_relaxed);
  const int64_t forced = scoped ? scoped : switch_chunks();
  if (forced > 0) {
    want = most >= 2 ? forced : 1;
  } else if (p.work_ns >= kRowSplitMinNs) {
    want = std::min<int64_t>(kRowMaxChunks,
                             (int64_t)std::floor(p.work_ns / kRowChunkNs));
  }
  p.chunks = std::max<int64_t>(1, std::min(want, most));
  return p;
}

namespace {
std::atomic<int> g_active_chains{0};
std::atomic<int> g_reserved_helpers{0};
std::atomic<int64_t> g_team_runs{0}, g_serial_runs{0};
}  // namespace

RowDispatchCounts row_dispatch_counts() {
  return {g_team_runs.load(std::memory_order_relaxed),
          g_serial_runs.load(std::memory_order_relaxed)};
}

ActiveChainScope::ActiveChainScope() {
  g_active_chains.fetch_add(1, std::memory_order_relaxed);
}
ActiveChainScope::~ActiveChainScope() {
  g_active_chains.fetch_sub(1, std::memory_order_relaxed);
}
int active_chains() { return std::max(1, running_chains()); }
int running_chains() { return g_active_chains.load(std::memory_order_relaxed); }

int row_threads(int team_threads) {
  const int per_chain = std::max(1, performance_cores() / active_chains());
  return std::max(1, std::min(team_threads, per_chain));
}

HelperReservation::HelperReservation(int want) {
  if (want <= 0) return;
  const int cores = performance_cores();
  int held = g_reserved_helpers.load(std::memory_order_relaxed);
  for (;;) {
    const int take = std::min(want, cores - active_chains() - held);
    if (take <= 0) return;
    if (g_reserved_helpers.compare_exchange_weak(held, held + take,
                                                 std::memory_order_relaxed)) {
      helpers_ = take;
      return;
    }
  }
}
HelperReservation::~HelperReservation() {
  if (helpers_ > 0)
    g_reserved_helpers.fetch_sub(helpers_, std::memory_order_relaxed);
}
int reserved_helpers() {
  return g_reserved_helpers.load(std::memory_order_relaxed);
}

namespace {
// The threads that row_for would run `plan` on: more than one only with a
// team, enough work and spare cores.
int dispatch_threads(const KernelCtx& ctx, const RowPlan& plan) {
  // A ParForOnly context (spare cores on auto) lends its team to outlined
  // loops alone.
  if (plan.chunks <= 1 || plan.work_ns < kRowDispatchMinNs ||
      ctx.eval_state == nullptr || ctx.eval_state->reduce == nullptr ||
      ctx.eval_state->reduce->parfor_only())
    return 1;
  return row_threads(ctx.eval_state->reduce->team().threads());
}
}  // namespace

bool row_dispatches(const KernelCtx& ctx, const RowPlan& plan) {
  return dispatch_threads(ctx, plan) > 1;
}

void row_for(const KernelCtx& ctx, const RowPlan& plan, void* state,
             void (*fn)(void*, size_t)) {
  if (const int threads = dispatch_threads(ctx, plan); threads > 1) {
    g_team_runs.fetch_add(1, std::memory_order_relaxed);
    ctx.eval_state->reduce->team().run((size_t)plan.chunks, state, fn, threads);
    return;
  }
  if (plan.chunks > 1) g_serial_runs.fetch_add(1, std::memory_order_relaxed);
  ir::parfor(nullptr, (size_t)plan.chunks, state, fn);
}

}  // namespace stanli
