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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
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

// The shared ChunkPlan (parallel_chunk.hpp) against the three partitions
// that it replaced, written out as they were: row kernels' RowPlan (aligned
// floor(rows * c / chunks)), reduce_sum's ParForPartition (n * p / chunks)
// and OP_PAR_FOR's overflow-safe ParForSpec::partition_point over [lo, hi].
// Every boundary must match, so that the chunks and every bit of a chunked
// result stay as they were.
void check_shared_partition() {
  const auto old_row_begin = [](int64_t rows, int64_t chunks, int64_t align,
                                int64_t c) -> int64_t {
    return c <= 0 ? 0 : (rows * c / chunks) / align * align;
  };
  const auto old_row_end = [&](int64_t rows, int64_t chunks, int64_t align,
                               int64_t c) -> int64_t {
    return c + 1 >= chunks ? rows : old_row_begin(rows, chunks, align, c + 1);
  };
  const auto old_point = [](int64_t total, int64_t chunks,
                            int64_t c) -> int64_t {
    const int64_t q = total / chunks;
    const uint64_t r = (uint64_t)(total % chunks);
    return q * c + (int64_t)((r * (uint64_t)c) / (uint64_t)chunks);
  };
  const auto old_longest = [](int64_t total, int64_t chunks) -> int64_t {
    return total / chunks + (total % chunks != 0 ? 1 : 0);
  };
  int64_t mismatches = 0, cases = 0;
  const int64_t sizes[] = {0,    1,      2,       3,        7,
                           31,   32,     33,      97,       1000,
                           4096, 123457, 1 << 20, 10000019, (int64_t)1 << 31};
  for (const int64_t n : sizes)
    for (int64_t chunks = 1; chunks <= 40; ++chunks)
      for (const int64_t align : {1, 2, 3, 8, 16}) {
        ++cases;
        const ChunkPlan p{n, chunks, align};
        for (int64_t c = 0; c < chunks; ++c) {
          if (p.begin(c) != old_row_begin(n, chunks, align, c) ||
              p.end(c) != old_row_end(n, chunks, align, c))
            ++mismatches;
          if (align != 1) continue;
          // ParForPartition: begin n * c / chunks, end n * (c + 1) / chunks.
          const ir::ParForPartition q{n, chunks};
          if (q.begin(c) != n * c / chunks || q.end(c) != n * (c + 1) / chunks)
            ++mismatches;
          // ParForSpec over trips [lo, lo + n - 1].
          if (p.begin(c) != old_point(n, chunks, c) ||
              p.end(c) != old_point(n, chunks, c + 1))
            ++mismatches;
        }
        if (align == 1 && p.longest() != old_longest(n, chunks)) ++mismatches;
      }
  expect_true("shared partition: " + std::to_string(cases) +
                  " plans match the old formulas",
              mismatches == 0);
  // reduce_sum's parfor_partition still returns ChunkPlans with align 1.
  const ir::ParForPartition big = ir::parfor_partition(1000000, 10);
  expect_true("parfor_partition: chunk length cap",
              big.chunks == 245 && big.align == 1 && big.end(244) == 1000000 &&
                  big.end(0) - big.begin(0) <= ir::kParForMaxChunkLen);
}

// The cost rules (ChunkCost) give the chunk counts that each layer had.
void check_chunk_cost() {
  expect_true("row cost: below split min",
              kRowChunkCost.chunks(99999, 32) == 1);
  expect_true("row cost: 450 us -> 22",
              kRowChunkCost.chunks(450000, 1000) == 22);
  expect_true("row cost: capped by kParallelMaxChunks",
              kRowChunkCost.chunks(1e9, 1 << 20) == kParallelMaxChunks);
  expect_true("row cost: capped by cap", kRowChunkCost.chunks(1e9, 3) == 3);
  expect_true("row cost: cap 0", kRowChunkCost.chunks(1e9, 0) == 0);
  expect_true("row cost: infinite work",
              kRowChunkCost.chunks(INFINITY, 1000) == kParallelMaxChunks);
  expect_true("row cost: NaN work", kRowChunkCost.chunks(NAN, 1000) == 1);
  expect_true("loop cost: below split min",
              kLoopChunkCost.chunks(199999, 32) == 1);
  expect_true("loop cost: 300 us -> 10",
              kLoopChunkCost.chunks(300000, 1000) == 10);
}

// ChunkScope overrides one layer only, nests, and restores.
void check_chunk_scope() {
  expect_true("scope: none", forced_chunks(ChunkLayer::Row) == 0 &&
                                 forced_chunks(ChunkLayer::Loop) == 0);
  {
    ChunkScope loop(ChunkLayer::Loop, -1);
    expect_true("scope: loop only", forced_chunks(ChunkLayer::Loop) == -1 &&
                                        forced_chunks(ChunkLayer::Row) == 0);
    expect_true("scope: loop scope leaves rows alone",
                row_plan(97, 1.0, 8).chunks == 1);
    {
      ChunkScope row(ChunkLayer::Row, 3);
      expect_true("scope: nested", forced_chunks(ChunkLayer::Row) == 3 &&
                                       forced_chunks(ChunkLayer::Loop) == -1);
    }
    expect_true("scope: inner restored", forced_chunks(ChunkLayer::Row) == 0);
    // A negative count means nothing to row kernels.
    ChunkScope row(ChunkLayer::Row, -2);
    expect_true("scope: negative row count is the rule",
                row_plan(97, 1.0, 8).chunks == 1);
  }
  expect_true("scope: restored", forced_chunks(ChunkLayer::Row) == 0 &&
                                     forced_chunks(ChunkLayer::Loop) == 0);
}

void check_plan() {
  // Below the threshold: one chunk.
  expect_true("small: one chunk", row_plan(1000, 4.5, 8).chunks == 1);
  expect_true("just under: one chunk",
              row_plan(22222, 4.5, 8).chunks == 1);  // 99999 ns
  expect_true("empty: one chunk", row_plan(0, 4.5, 8).chunks == 1);
  // About kRowChunkCost.chunk_ns per chunk: 1e5 rows at 4.5 ns is 450 us, 22
  // chunks.
  const RowPlan p = row_plan(100000, 4.5, 8);
  expect_true("1e5 rows: 22 chunks", p.chunks == 22);
  check_partition(p, "1e5 rows");
  // At most kParallelMaxChunks.
  expect_true("1e7 rows: capped",
              row_plan(10000000, 4.5, 256).chunks == kParallelMaxChunks);
  check_partition(row_plan(10000000, 4.5, 256), "1e7 rows");
  // Every chunk keeps at least `align` rows.
  const RowPlan tight = row_plan(64, 1e5, 16);
  expect_true("64 rows of align 16: 4 chunks", tight.chunks == 4);
  check_partition(tight, "64 rows");
  // The same inputs give the same plan, on any thread.
  expect_true("repeatable", row_plan(123457, 3.3, 8).chunks ==
                                row_plan(123457, 3.3, 8).chunks);
  // A ChunkScope (Row) forces the count for calls of at least 2 * align rows.
  {
    ChunkScope force(ChunkLayer::Row, 5);
    const RowPlan f = row_plan(97, 1.0, 8);
    expect_true("forced: 5 chunks", f.chunks == 5);
    check_partition(f, "forced");
    expect_true("forced, too short: one chunk",
                row_plan(15, 1.0, 8).chunks == 1);
    ChunkScope inner(ChunkLayer::Row, 0);
    expect_true("nested scope 0: rule again", row_plan(97, 1.0, 8).chunks == 1);
  }
  expect_true("scope restored", row_plan(97, 1.0, 8).chunks == 1);
}

void check_for() {
  KernelCtx ctx;
  ChunkScope force(ChunkLayer::Row, 6);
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
  const DispatchCounts before = dispatch_counts(ChunkLayer::Row);
  row_for(ctx, p, count);
  bool once = true;
  for (auto& r : runs) once = once && r.load() == 1;
  expect_true("row_for on a team runs every chunk once", once);
  if (performance_cores() >= 2)
    expect_true("row_for dispatched to the team",
                dispatch_counts(ChunkLayer::Row).team == before.team + 1);
  // Below kRowDispatchMinNs it stays on this thread.
  ChunkScope force(ChunkLayer::Row, 4);
  const RowPlan small = row_plan(1000, 1.0, 8);
  auto none = [&](int64_t) {};
  row_for(ctx, small, none);
  expect_true("a small call stays serial",
              dispatch_counts(ChunkLayer::Row).serial >= before.serial + 1);
}

// Many short runs back to back, each with more chunks than the one before
// (the count climbs from 2 to 64 and starts again), on a team whose workers
// arrive late. Each run's state lives on the heap and is freed as soon as
// run() returns, so a worker that runs a chunk of a finished run, or runs a
// chunk twice, or a run() that returns before its last chunk is done, shows
// up as a wrong count here and as a use-after-free under AddressSanitizer.
void check_team_generations() {
  if (!thread_safe_build()) return;
  struct Run {
    std::vector<std::atomic<int>> hits;
    std::atomic<bool> closed{false};
    explicit Run(size_t n) : hits(n) {}
  };
  static std::atomic<int64_t> stale{0}, on_workers{0};
  static std::atomic<int> sleeps{0};
  static std::thread::id caller;
  caller = std::this_thread::get_id();
  ir::ParForTeam team(6);
  int64_t wrong = 0;
  const auto work = [](void* s, size_t c) {
    auto* run = static_cast<Run*>(s);
    if (run->closed.load(std::memory_order_relaxed)) stale.fetch_add(1);
    run->hits[c].fetch_add(1, std::memory_order_relaxed);
    if (std::this_thread::get_id() != caller) {
      on_workers.fetch_add(1, std::memory_order_relaxed);
    } else if (on_workers.load(std::memory_order_relaxed) == 0 &&
               c + 1 == run->hits.size() &&
               sleeps.fetch_add(1, std::memory_order_relaxed) < 50) {
      // On an oversubscribed CI runner, give a sleeping worker time to wake
      // and claim a remaining chunk before the caller drains the run.
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // About a microsecond of work, so that the workers help and the team
    // keeps them.
    volatile double x = 1.0;
    for (int k = 0; k < 300; ++k) x = x * 1.0000001 + 1e-9;
  };
  for (uint64_t g = 0; g < 20000; ++g) {
    const size_t count = 2 + g % 63;
    auto run = std::make_unique<Run>(count);
    team.run(count, run.get(), work);
    for (auto& h : run->hits) wrong += h.load(std::memory_order_relaxed) != 1;
    run->closed.store(true, std::memory_order_relaxed);
  }
  expect_true("team generations: every chunk of every run once (" +
                  std::to_string(wrong) + " wrong)",
              wrong == 0);
  expect_true("team generations: no chunk after its run returned (" +
                  std::to_string(stale.load()) + ")",
              stale.load() == 0);
  std::printf("team generations: %lld chunks on workers\n",
              (long long)on_workers.load());
  expect_true("team generations: workers ran chunks", on_workers.load() > 0);
}

// The team's protocol (the state machine in stanlir_parfor.cpp), one
// caller and two workers over two runs of 2 and then 3 chunks, at the grain
// of its atomic steps: every interleaving of them. A run's fields are
// written in two halves on either side of zeroing the finished count, so
// that a thread that reads them while they change sees two runs. A worker
// may sleep and wake at any time, which the model covers by letting it take
// its next step at any time.
namespace claim_model {

using ir::parfor_claim;
using ir::parfor_post;
using ir::ParForClaim;

constexpr int kRuns = 2, kThreads = 3;  // thread 0 is the caller
constexpr uint32_t kCount[kRuns] = {2, 3};
enum Pc : uint8_t {
  kWriteFirst,    // caller: the first half of the run's fields
  kZeroFinished,  // caller: finished = 0
  kWriteSecond,   // caller: the second half
  kPost,          // caller: word = parfor_post(word, count)
  kLoad,          // c = word; claim if it can
  kCas,           // word == c ? word = next : c = word
  kReadFirst,     // the chunk reads the run's fields
  kReadSecond,    //
  kFinish,        // finished += 1
  kWait,          // caller: until finished == count, then return
  kDone,          // caller: both runs returned
  kIdle,          // worker: until the word's generation changes
};
const char* const kPcNames[] = {"write first half",
                                "zero finished",
                                "write second half",
                                "post",
                                "load",
                                "cas",
                                "read first half",
                                "read second half",
                                "finish",
                                "wait",
                                "done",
                                "idle"};

struct Thread {
  uint8_t pc = kIdle;
  uint32_t gen = 0;  // the generation it claims from; run gen - 1
  uint64_t c = 0;    // the word it loaded
  uint32_t chunk = 0;
  uint8_t first = 0;  // the first half of the fields, as it read it
};

struct State {
  uint64_t word = 0;
  uint8_t first = 0, second = 0;  // run + 1 whose fields these are
  uint8_t finished = 0;
  uint8_t run = 0;  // the caller's run
  uint8_t hits[kRuns][3] = {};
  uint8_t returned = 0;  // bit k: run k has returned
  Thread t[kThreads];
  std::string key() const {
    std::string k;
    const auto put = [&](uint64_t v) { k.append((const char*)&v, sizeof v); };
    put(word);
    put(first | second << 8 | finished << 16 | run << 24 |
        (uint64_t)returned << 32);
    for (const auto& h : hits)
      for (uint8_t x : h) put(x);
    for (const Thread& th : t) {
      put(th.pc | (uint64_t)th.chunk << 8 | (uint64_t)th.first << 40);
      put(th.gen);
      put(th.c);
    }
    return k;
  }
};

struct Search {
  std::unordered_set<std::string> seen;
  std::vector<std::string> path;
  std::string failure;
  int64_t terminals = 0;

  // Thread i's next step on s. Returns false when it cannot move.
  bool step(State& s, int i) {
    Thread& t = s.t[i];
    const bool caller = i == 0;
    const auto fail = [&](const std::string& what) {
      if (failure.empty()) failure = what;
    };
    const auto after_load = [&] {
      ParForClaim next;
      uint32_t chunk;
      const bool can =
          parfor_claim(ParForClaim::unpack(t.c), t.gen, &next, &chunk);
      t.pc = can ? kCas : caller ? kWait : kIdle;
    };
    const int run = (int)t.gen - 1;
    switch (t.pc) {
      case kWriteFirst:
        s.first = s.run + 1;
        t.pc = kZeroFinished;
        return true;
      case kZeroFinished:
        s.finished = 0;
        t.pc = kWriteSecond;
        return true;
      case kWriteSecond:
        s.second = s.run + 1;
        t.pc = kPost;
        return true;
      case kPost: {
        const ParForClaim w = ParForClaim::unpack(s.word);
        if (w.left != 0) fail("post on an open word");
        const ParForClaim open = parfor_post(w, kCount[s.run]);
        s.word = open.pack();
        t.gen = open.gen;
        t.pc = kLoad;
        return true;
      }
      case kLoad:
        t.c = s.word;
        after_load();
        return true;
      case kCas: {
        if (s.word != t.c) {
          t.c = s.word;
          after_load();
          return true;
        }
        ParForClaim next;
        parfor_claim(ParForClaim::unpack(t.c), t.gen, &next, &t.chunk);
        s.word = next.pack();
        t.pc = kReadFirst;
        return true;
      }
      case kReadFirst:
        t.first = s.first;
        t.pc = kReadSecond;
        return true;
      case kReadSecond:
        if (s.returned >> run & 1)
          fail("a chunk of run " + std::to_string(run) +
               " ran after the run returned");
        if (t.first != run + 1 || s.second != run + 1)
          fail("a chunk of run " + std::to_string(run) +
               " read another run's fields");
        if (++s.hits[run][t.chunk] > 1)
          fail("chunk " + std::to_string(t.chunk) + " of run " +
               std::to_string(run) + " ran twice");
        t.pc = kFinish;
        return true;
      case kFinish:
        if (run != s.run)
          fail("a chunk of run " + std::to_string(run) +
               " counted toward run " + std::to_string(s.run));
        ++s.finished;
        t.pc = kLoad;
        return true;
      case kWait:
        if (s.finished != kCount[s.run]) return false;
        for (uint32_t c = 0; c < kCount[s.run]; ++c)
          if (s.hits[s.run][c] != 1)
            fail("run " + std::to_string(s.run) + " returned before chunk " +
                 std::to_string(c) + " ran");
        s.returned |= (uint8_t)(1 << s.run);
        ++s.run;
        t.pc = s.run == kRuns ? kDone : kWriteFirst;
        return true;
      case kIdle: {
        const uint32_t gen = ParForClaim::unpack(s.word).gen;
        if (gen == t.gen) return false;
        t.gen = gen;
        t.pc = kLoad;
        return true;
      }
      default:
        return false;
    }
  }

  void walk(const State& s) {
    if (!failure.empty() || !seen.insert(s.key()).second) return;
    bool moved = false;
    for (int i = 0; i < kThreads && failure.empty(); ++i) {
      State next = s;
      const uint8_t pc = next.t[i].pc;
      if (!step(next, i)) continue;
      moved = true;
      path.push_back(std::to_string(i) + ": " + kPcNames[pc]);
      if (failure.empty()) walk(next);
      if (failure.empty()) path.pop_back();
    }
    if (moved || !failure.empty()) return;
    ++terminals;
    if (s.t[0].pc != kDone) failure = "no thread can move before run 1 returns";
  }
};

}  // namespace claim_model

void check_claim_protocol() {
  using namespace claim_model;
  using ir::ParForClaim;
  State start;
  start.t[0].pc = kWriteFirst;
  Search search;
  search.walk(start);
  std::string trace;
  for (const std::string& p : search.path) trace += "\n  " + p;
  expect_true("claim protocol: every interleaving keeps the invariants" +
                  (search.failure.empty() ? std::string()
                                          : ": " + search.failure + trace),
              search.failure.empty());
  // The search is not empty: the interleavings of three threads reach
  // thousands of states and end in many different orders.
  std::printf("claim protocol: %zu states, %lld final states\n",
              search.seen.size(), (long long)search.terminals);
  expect_true("claim protocol: states explored", search.seen.size() > 1000);
  // The generation wraps around, and a claim still needs the word's own.
  const ParForClaim wrapped = parfor_post({0xffffffffu, 0}, 3);
  ParForClaim next;
  uint32_t chunk = 0;
  expect_true("claim protocol: the generation wraps",
              wrapped.gen == 0 && wrapped.left == 3);
  expect_true(
      "claim protocol: a claim after the wrap",
      parfor_claim(wrapped, 0, &next, &chunk) && chunk == 2 && next.left == 2);
  expect_true("claim protocol: no claim from the generation before",
              !parfor_claim(wrapped, 0xffffffffu, &next, &chunk));
  expect_true("claim protocol: the word round-trips",
              ParForClaim::unpack(wrapped.pack()).gen == 0 &&
                  ParForClaim::unpack(ParForClaim{7, 9}.pack()).left == 9);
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
    std::vector<double> a0;
    const std::vector<double> one = run(nullptr, &a0);
    if (!thread_safe_build()) return;
    for (const int threads : {2, 4}) {
      ReduceExecutionContext team(threads);
      const int64_t before = dispatch_counts(ChunkLayer::Row).team;
      std::vector<double> a;
      const std::vector<double> got = run(&team, &a);
      const std::string on = " with a team of " + std::to_string(threads) + tag;
      expect_true("OP_REDUCE_ROWS: same values" + on, one == got);
      expect_true("OP_REDUCE_ROWS: same adjoints" + on, a0 == a);
      if (row_threads(threads) > 1)
        expect_true("OP_REDUCE_ROWS ran on the team" + on,
                    dispatch_counts(ChunkLayer::Row).team >= before + 2);
    }
  }
}

}  // namespace

int main() {
  check_shared_partition();
  check_chunk_cost();
  check_chunk_scope();
  check_plan();
  check_for();
  check_team();
  check_claim_protocol();
  check_team_generations();
  check_reduce_rows();
  return finish("test_row_kernel");
}
