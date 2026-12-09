#include <stanli/row_kernel.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/stanlir_parfor.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace stanli {

namespace {
thread_local int64_t t_forced_chunks = 0;

int64_t switch_chunks() {
  static const int64_t chunks = [] {
    const char* v = debug_env("STANLI_ROW_CHUNKS");
    return v ? std::max<int64_t>(0, std::atoll(v)) : int64_t(0);
  }();
  return chunks;
}
}  // namespace

RowSplitScope::RowSplitScope(int64_t chunks) : previous_(t_forced_chunks) {
  t_forced_chunks = chunks;
}
RowSplitScope::~RowSplitScope() { t_forced_chunks = previous_; }

RowPlan row_plan(int64_t rows, double ns_per_row, int64_t align) {
  RowPlan p;
  p.rows = std::max<int64_t>(rows, 0);
  p.align = std::max<int64_t>(align, 1);
  p.work_ns = double(p.rows) * ns_per_row;
  const int64_t most = p.rows / p.align;  // chunks of at least `align` rows
  int64_t want = 1;
  const int64_t forced = t_forced_chunks ? t_forced_chunks : switch_chunks();
  if (forced > 0) {
    want = most >= 2 ? forced : 1;
  } else if (p.work_ns >= kRowSplitMinNs) {
    want = std::min<int64_t>(kRowMaxChunks,
                             (int64_t)std::floor(p.work_ns / kRowChunkNs));
  }
  p.chunks = std::max<int64_t>(1, std::min(want, most));
  return p;
}

void row_for(const KernelCtx& ctx, const RowPlan& plan, void* state,
             void (*fn)(void*, size_t)) {
  (void)ctx;
  ir::parfor(nullptr, (size_t)plan.chunks, state, fn);
}

}  // namespace stanli
