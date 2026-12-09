// row_plan and row_for (stanli/row_kernel.hpp): the partition of a row
// kernel depends on its rows and cost per row alone, and row_for runs every
// chunk once and reports the lowest failing chunk.
#include "expect.hpp"

#include <stanli/kernel_types.hpp>
#include <stanli/row_kernel.hpp>

#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

void check_partition(const RowPlan& p, const std::string& what) {
  expect_true(what + ": first chunk starts at 0", p.begin(0) == 0);
  expect_true(what + ": last chunk ends at rows", p.end(p.chunks - 1) == p.rows);
  for (int64_t c = 0; c < p.chunks; ++c) {
    expect_true(what + ": chunk " + std::to_string(c) + " not empty",
                p.end(c) > p.begin(c));
    if (c + 1 < p.chunks)
      expect_true(what + ": chunk " + std::to_string(c) + " aligned",
                  p.end(c) % p.align == 0 && p.end(c) == p.begin(c + 1));
  }
}

void check_plan() {
  // Below the threshold: one chunk.
  expect_true("small: one chunk", row_plan(1000, 4.5, 8).chunks == 1);
  expect_true("just under: one chunk",
              row_plan(22222, 4.5, 8).chunks == 1);  // 99999 ns
  expect_true("empty: one chunk", row_plan(0, 4.5, 8).chunks == 1);
  // About kRowChunkNs per chunk: 1e5 rows at 4.5 ns is 450 us, 22 chunks.
  const RowPlan p = row_plan(100000, 4.5, 8);
  expect_true("1e5 rows: 22 chunks", p.chunks == 22);
  check_partition(p, "1e5 rows");
  // At most kRowMaxChunks.
  expect_true("1e7 rows: capped",
              row_plan(10000000, 4.5, 256).chunks == kRowMaxChunks);
  check_partition(row_plan(10000000, 4.5, 256), "1e7 rows");
  // Every chunk keeps at least `align` rows.
  const RowPlan tight = row_plan(64, 1e5, 16);
  expect_true("64 rows of align 16: 4 chunks", tight.chunks == 4);
  check_partition(tight, "64 rows");
  // The same inputs give the same plan, on any thread.
  expect_true("repeatable", row_plan(123457, 3.3, 8).chunks ==
                                row_plan(123457, 3.3, 8).chunks);
  // A RowSplitScope forces the count for calls of at least 2 * align rows.
  {
    RowSplitScope force(5);
    const RowPlan f = row_plan(97, 1.0, 8);
    expect_true("forced: 5 chunks", f.chunks == 5);
    check_partition(f, "forced");
    expect_true("forced, too short: one chunk", row_plan(15, 1.0, 8).chunks == 1);
    RowSplitScope inner(0);
    expect_true("nested scope 0: rule again", row_plan(97, 1.0, 8).chunks == 1);
  }
  expect_true("scope restored", row_plan(97, 1.0, 8).chunks == 1);
}

void check_for() {
  KernelCtx ctx;
  RowSplitScope force(6);
  const RowPlan p = row_plan(600, 1.0, 1);
  std::vector<int> runs((size_t)p.chunks, 0);
  auto count = [&](int64_t c) { ++runs[(size_t)c]; };
  row_for(ctx, p, count);
  bool once = true;
  for (int r : runs) once = once && r == 1;
  expect_true("row_for runs every chunk once", once);
  // The lowest failing chunk's exception reaches the caller.
  auto fail = [&](int64_t c) {
    if (c == 2 || c == 4) throw std::runtime_error("chunk " + std::to_string(c));
  };
  std::string what;
  try {
    row_for(ctx, p, fail);
  } catch (const std::exception& e) {
    what = e.what();
  }
  expect_true("lowest failing chunk (" + what + ")", what == "chunk 2");
}

}  // namespace

int main() {
  check_plan();
  check_for();
  return finish("test_row_kernel");
}
