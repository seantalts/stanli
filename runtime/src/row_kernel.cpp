#include <stanli/row_kernel.hpp>

#include <stanli/dense_blas.hpp>
#include <stanli/stanlir_parfor.hpp>

#include <algorithm>
#include <atomic>

namespace stanli {

RowPlan row_plan(int64_t rows, double ns_per_row, int64_t align) {
  RowPlan p;
  p.rows = std::max<int64_t>(rows, 0);
  p.align = std::max<int64_t>(align, 1);
  p.work_ns = double(p.rows) * ns_per_row;
  const int64_t most = p.rows / p.align;  // chunks of at least `align` rows
  const int64_t forced = forced_chunks(ChunkLayer::Row);
  const int64_t want = forced > 0 ? (most >= 2 ? forced : 1)
                                  : kRowChunkCost.chunks(p.work_ns, most);
  p.chunks = std::max<int64_t>(1, std::min(want, most));
  return p;
}

namespace {
std::atomic<int> g_active_chains{0};
std::atomic<int> g_reserved_helpers{0};
}  // namespace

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
  if (plan.chunks <= 1 || plan.work_ns < kRowDispatchMinNs) return 1;
  const ir::ParForTeam* team = chunk_team(ctx);
  return team == nullptr ? 1 : row_threads(team->threads());
}
}  // namespace

bool row_dispatches(const KernelCtx& ctx, const RowPlan& plan) {
  return dispatch_threads(ctx, plan) > 1;
}

void row_for(const KernelCtx& ctx, const RowPlan& plan, void* state,
             void (*fn)(void*, size_t)) {
  if (const int threads = dispatch_threads(ctx, plan); threads > 1) {
    count_dispatch(ChunkLayer::Row, DispatchKind::Team);
    chunk_team(ctx)->run((size_t)plan.chunks, state, fn, threads);
    return;
  }
  if (plan.chunks > 1) count_dispatch(ChunkLayer::Row, DispatchKind::Serial);
  ir::parfor(nullptr, (size_t)plan.chunks, state, fn);
}

}  // namespace stanli
