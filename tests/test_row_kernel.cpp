// row_plan and row_for (stanli/row_kernel.hpp): the partition of a row
// kernel depends on its rows and cost per row alone, and row_for runs every
// chunk once and reports the lowest failing chunk.
#include "expect.hpp"

#include <stanli/dense_blas.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/threading.hpp>

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

void check_partition(const RowPlan& p, const std::string& what) {
  expect_true(what + ": first chunk starts at 0", p.begin(0) == 0);
  expect_true(what + ": last chunk ends at rows",
              p.end(p.chunks - 1) == p.rows);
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
    expect_true("forced, too short: one chunk",
                row_plan(15, 1.0, 8).chunks == 1);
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
    if (c == 2 || c == 4)
      throw std::runtime_error("chunk " + std::to_string(c));
  };
  std::string what;
  try {
    row_for(ctx, p, fail);
  } catch (const std::exception& e) {
    what = e.what();
  }
  expect_true("lowest failing chunk (" + what + ")", what == "chunk 2");
}

// A team takes chunks as its workers come: every chunk runs once, for any
// number of workers that a run may take, and the lowest failing chunk's
// exception reaches the caller.
void check_team() {
  if (!thread_safe_build()) return;
  ir::ParForTeam team(4);
  for (int max_threads : {1, 2, 3, 4, 100}) {
    for (int rep = 0; rep < 50; ++rep) {
      std::vector<std::atomic<int>> runs(37);
      auto count = [&](int64_t c) { runs[(size_t)c].fetch_add(1); };
      using F = decltype(count);
      team.run(
          runs.size(), &count,
          [](void* s, size_t c) { (*static_cast<F*>(s))((int64_t)c); },
          max_threads);
      bool once = true;
      for (auto& r : runs) once = once && r.load() == 1;
      expect_true("team runs every chunk once, max_threads " +
                      std::to_string(max_threads),
                  once);
    }
    auto fail = [&](int64_t c) {
      if (c == 5 || c == 30) throw std::runtime_error(std::to_string(c));
    };
    using G = decltype(fail);
    std::string what;
    try {
      team.run(
          37, &fail,
          [](void* s, size_t c) { (*static_cast<G*>(s))((int64_t)c); },
          max_threads);
    } catch (const std::exception& e) {
      what = e.what();
    }
    expect_true("team: lowest failing chunk (" + what + ")", what == "5");
  }
  // row_for hands a large call to the evaluation's team.
  ReduceExecutionContext chain(4);
  EvalState eval;
  eval.reduce = &chain;
  KernelCtx ctx;
  ctx.eval_state = &eval;
  const RowPlan p = row_plan(1000000, 10.0, 8);  // 10 ms of work
  std::vector<std::atomic<int>> runs((size_t)p.chunks);
  auto count = [&](int64_t c) { runs[(size_t)c].fetch_add(1); };
  const RowDispatchCounts before = row_dispatch_counts();
  row_for(ctx, p, count);
  bool once = true;
  for (auto& r : runs) once = once && r.load() == 1;
  expect_true("row_for on a team runs every chunk once", once);
  if (performance_cores() >= 2)
    expect_true("row_for dispatched to the team",
                row_dispatch_counts().team == before.team + 1);
  // Below kRowDispatchMinNs it stays on this thread.
  RowSplitScope force(4);
  const RowPlan small = row_plan(1000, 1.0, 8);
  auto none = [&](int64_t) {};
  row_for(ctx, small, none);
  expect_true("a small call stays serial",
              row_dispatch_counts().serial >= before.serial + 1);
}

// OP_REDUCE_ROWS cuts its rows into chunks; rows are independent, so a team
// gives the bits of one thread.
void check_reduce_rows() {
  const Kernel* k = find_kernel(OP_REDUCE_ROWS);
  expect_true("OP_REDUCE_ROWS declares its rows", k && k->row_cost);
  if (!k || !k->row_cost) return;
  const int64_t N = 100000, K = 5;
  std::vector<double> x((size_t)(N * K));
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.37 * (double)i) * 3;
  // Row-major rows, then the rows of a column-major block (strided).
  for (const bool strided : {false, true}) {
    const int idata[5] = {(int)K, 0, 0, strided ? 1 : (int)K,
                          strided ? (int)N : 1};
    const std::string tag = strided ? " (strided)" : "";
    const auto run = [&](ReduceExecutionContext* team,
                         std::vector<double>* adj) {
      std::vector<double> out((size_t)N), seed((size_t)N);
      for (int64_t r = 0; r < N; ++r) seed[(size_t)r] = 1.0 + 0.01 * (double)r;
      adj->assign(x.size(), 0.0);
      EvalState eval;
      eval.reduce = team;
      KernelCtx c;
      c.in[0] = Desc{x.data(), N * K};
      c.n_in = 1;
      c.out = Desc{out.data(), N};
      c.idata = idata;
      c.n_idata = 5;
      c.variant = (uint8_t)ir::ReduceOp::LogSumExp;
      c.eval_state = &eval;
      k->forward(c);
      c.out_adj_vec = Desc{seed.data(), N};
      c.in_adj[0] = Desc{adj->data(), N * K};
      k->backward(c);
      return out;
    };
    std::vector<double> a0, a4;
    const std::vector<double> one = run(nullptr, &a0);
    if (!thread_safe_build()) return;
    ReduceExecutionContext team(4);
    const int64_t before = row_dispatch_counts().team;
    const std::vector<double> four = run(&team, &a4);
    expect_true("OP_REDUCE_ROWS: same values with a team" + tag, one == four);
    expect_true("OP_REDUCE_ROWS: same adjoints with a team" + tag, a0 == a4);
    if (performance_cores() >= 2)
      expect_true("OP_REDUCE_ROWS ran on the team" + tag,
                  row_dispatch_counts().team >= before + 2);
  }
}

}  // namespace

int main() {
  check_plan();
  check_for();
  check_team();
  check_reduce_rows();
  return finish("test_row_kernel");
}
